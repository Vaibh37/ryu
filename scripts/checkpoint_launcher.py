#!/usr/bin/env python3
"""Experimental privileged Linux checkpoint launcher.

Install as root-owned operator code, inside a private mount namespace.
The Rust HTTP service must run as a different, explicitly authorized uid.
Do not expose the Unix socket to an untrusted user. No public listener.
"""
import argparse
import errno
import json
import os
from pathlib import Path
import re
import selectors
import signal
import socket
import stat
import struct
import subprocess
import threading
import time
import uuid

PINNED_RUNSC_VERSION = "runsc version release-20261123.2"
HOST_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
ENV = [
    "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp", "XDG_CACHE_HOME=/tmp/.cache",
    "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
    "BLIS_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1",
]
MAX_WIRE = 1_300_000
MEMORY = 1073741824
BOOTSTRAP = r"""
import os, random, struct, sys, types
import numpy as np
import torch
assert torch.version.cuda is None
# Complete lazy CPU seed initialization before saving the trusted template.
torch.manual_seed(0)
def exact(size):
    data = bytearray()
    while len(data) < size:
        chunk = os.read(0, size-len(data))
        if not chunk:
            raise EOFError("incomplete frame")
        data.extend(chunk)
    return bytes(data)
# Saved before any per-job bytes arrive; jobs supply fresh host entropy.
os.write(1, b"RYU_CHECKPOINT_READY_V1\n")
seed = exact(32)
random.seed(seed)
np.random.seed(int.from_bytes(seed[:4], 'big'))
torch.manual_seed(int.from_bytes(seed[4:12], 'big') & ((1<<63)-1))
size = struct.unpack("!I", exact(4))[0]
if not 1 <= size <= 65536:
    raise ValueError("invalid code frame")
code = exact(size).decode('utf-8')
del seed, size
main = types.ModuleType('__main__')
main.__loader__ = sys.modules['__main__'].__loader__
sys.modules['__main__'] = main
sys.argv = ['-c']
exec(compile(code, '<string>', 'exec', dont_inherit=True), main.__dict__)
"""
READY = b"RYU_CHECKPOINT_READY_V1\n"
OUTPUT_LIMIT = 65536


def close(fd):
    try:
        os.close(fd)
    except OSError as e:
        if e.errno != errno.EBADF:
            raise


class Streams:
    def __init__(self):
        self.rin, self.win = os.pipe()
        self.rout, self.wout = os.pipe()
        self.rerr, self.werr = os.pipe()
        self.fds = [self.rin, self.win, self.rout, self.wout, self.rerr, self.werr]

    def guest(self):
        return dict(stdin=self.rin, stdout=self.wout, stderr=self.werr)

    def close_guest_ends(self):
        for fd in (self.rin, self.wout, self.werr):
            self.close_fd(fd)

    def close_fd(self, fd):
        if fd in self.fds:
            close(fd)
            self.fds.remove(fd)

    def close(self):
        for fd in self.fds[:]:
            self.close_fd(fd)


def collect_ready(io, timeout=30):
    data = b""
    end = time.monotonic()+timeout
    with selectors.DefaultSelector() as sel:
        sel.register(io.rout, selectors.EVENT_READ)
        while len(data) < len(READY):
            if not sel.select(max(0, end-time.monotonic())):
                raise TimeoutError("template ready marker absent")
            chunk = os.read(io.rout, len(READY)-len(data))
            if not chunk:
                raise RuntimeError("template output closed")
            data += chunk
    assert data == READY, repr(data)


def bounded_io(io, proc, payload, timeout=3):
    """Host deadline and hard retained-output cap; never read unbounded data."""
    start = time.monotonic()
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    sent = 0
    reason = None
    with selectors.DefaultSelector() as sel:
        for fd, events, kind in ((io.win, selectors.EVENT_WRITE, "stdin"),
                                 (io.rout, selectors.EVENT_READ, "stdout"),
                                 (io.rerr, selectors.EVENT_READ, "stderr")):
            os.set_blocking(fd, False)
            sel.register(fd, events, kind)
        while sel.get_map():
            remaining = timeout-(time.monotonic()-start)
            if remaining <= 0:
                reason = "timeout"
                break
            for key, _ in sel.select(min(remaining, .05)):
                fd, kind = key.fd, key.data
                if kind == "stdin":
                    try:
                        sent += os.write(fd, payload[sent:sent+4096])
                    except BrokenPipeError:
                        sel.unregister(fd)
                        io.close_fd(fd)
                        continue
                    except BlockingIOError:
                        continue
                    if sent == len(payload):
                        sel.unregister(fd)
                        io.close_fd(fd)
                else:
                    try:
                        data = os.read(fd, 4096)
                    except BlockingIOError:
                        continue
                    if not data:
                        sel.unregister(fd)
                        io.close_fd(fd)
                        continue
                    room = OUTPUT_LIMIT-len(buffers["stdout"])-len(buffers["stderr"])
                    buffers[kind].extend(data[:room])
                    if len(data) > room:
                        reason = "output_limit"
                        break
            if reason:
                break
            # A runtime exit closes the original streams. A broken stream that
            # hangs after process exit is still bounded by the deadline.
        if reason is None:
            remaining = max(.01, timeout-(time.monotonic()-start))
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                reason = "timeout"
    return reason or "exited", proc.poll(), bytes(buffers["stdout"]), bytes(buffers["stderr"]), sent



class Invalid(Exception):
    pass


def trusted_path(path):
    """Root-owned, non-symlink path with no unprivileged writable ancestors."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("absolute trusted path required")
    for item in (path, *path.parents):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise ValueError("untrusted operator path: " + str(item))
    return path


def validate_request(value):
    if type(value) is not dict or set(value) != {"code","stdin","timeout_ms","memory_mib"}:
        raise Invalid()
    code, stdin = value["code"], value["stdin"]
    timeout, memory = value["timeout_ms"], value["memory_mib"]
    if not isinstance(code, str) or not isinstance(stdin, str):
        raise Invalid()
    if type(timeout) is not int or not 100 <= timeout <= 15000 or type(memory) is not int or memory != 1024:
        raise Invalid()
    try:
        data, input_data = code.encode(), stdin.encode()
    except UnicodeError as e:
        raise Invalid() from e
    if not code.strip() or "\0" in code or len(data)>65536 or len(input_data)>131072:
        raise Invalid()
    return data, input_data, timeout


def read_exact(conn, count, end):
    data = bytearray()
    while len(data)<count:
        remain = end-time.monotonic()
        if remain<=0:
            raise TimeoutError()
        conn.settimeout(remain)
        chunk = conn.recv(min(65536,count-len(data)))
        if not chunk:
            raise Invalid()
        data.extend(chunk)
    return bytes(data)


def no_duplicates(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise Invalid()
        result[key]=value
    return result


def read_request(conn):
    end = time.monotonic()+5
    n, = struct.unpack("!I",read_exact(conn,4,end))
    if n==0 or n>MAX_WIRE:
        raise Invalid()
    try:
        return json.loads(read_exact(conn,n,end),object_pairs_hook=no_duplicates)
    except (UnicodeError,ValueError,RecursionError) as e:
        raise Invalid() from e


def send(conn, status, result=None):
    reply = {"protocol":1,"status":status}
    if result is not None:
        reply["result"]=result
    body=json.dumps(reply,ensure_ascii=True,separators=(",",":")).encode()
    if len(body)>MAX_WIRE:
        raise RuntimeError("reply bound exceeded")
    conn.settimeout(5)
    conn.sendall(struct.pack("!I",len(body))+body)


class Launcher:
    def __init__(self, state, workers):
        self.state = state
        self.private = trusted_path(state/"private")
        self.rootfs = trusted_path(self.private/"rootfs")
        if not (self.rootfs/"usr/local/bin/python").exists():
            raise ValueError("approved CPU-only OCI rootfs is required")
        if stat.S_IMODE(self.private.stat().st_mode)!=0o700:
            raise ValueError("private state must be mode 0700")
        self.work = self.private/"work"
        self.work.mkdir(mode=0o700)
        self.snapshot = self.work/"snapshot"
        self.runsc = trusted_path(self.state/"runsc")
        # Modern gVisor releases execute sidecar binaries from this sibling
        # directory, including after dropping privileges. Keep them trusted.
        sidecars=trusted_path(self.state/"gvisor-bin")
        if not sidecars.is_dir() or not any(sidecars.iterdir()):
            raise RuntimeError("verified gVisor sidecars required")
        for root, dirs, files in os.walk(sidecars,followlinks=False):
            for name in dirs+files:
                entry=trusted_path(Path(root)/name)
                if not (entry.is_dir() or entry.is_file()):
                    raise ValueError("invalid gVisor sidecar")
        version = subprocess.check_output([str(self.runsc),"--version"],env=HOST_ENV,timeout=5,text=True)
        if version.splitlines()[0].strip()!=PINNED_RUNSC_VERSION:
            raise RuntimeError("unverified gVisor release")
        self.prefix = [str(self.runsc),"--root",str(self.work/"runtime"),"--network=none",
                       "--restore-spec-validation=enforce"]
        self.jobs = threading.BoundedSemaphore(workers)
        self.fault = threading.Event()
        self.active = set()
        self.lock = threading.Lock()
        spec_dir = self.work/"spec"
        spec_dir.mkdir()
        self.command(["spec","--","/usr/local/bin/python"],cwd=spec_dir)
        self.spec = json.loads((spec_dir/"config.json").read_text())
        self.spec["root"]={"path":str(self.rootfs),"readonly":True}
        self.spec["process"].update({
            "terminal":False,"args":["/usr/local/bin/python","-I","-B","-u","-c",BOOTSTRAP],
            "env":ENV,"cwd":"/tmp","user":{"uid":65534,"gid":65534},"noNewPrivileges":True,
            "capabilities":{k:[] for k in ("bounding","effective","inheritable","permitted","ambient")},
            "rlimits":[{"type":"RLIMIT_NOFILE","hard":64,"soft":64},{"type":"RLIMIT_CORE","hard":0,"soft":0}],
        })
        self.spec["mounts"]=[m for m in self.spec["mounts"] if m["destination"]!="/tmp"]
        if any(m.get("type")=="bind" or "bind" in m.get("options",[]) for m in self.spec["mounts"]):
            raise RuntimeError("host bind mounts forbidden")
        self.spec["mounts"].append({"destination":"/tmp","type":"tmpfs","source":"tmpfs",
            "options":["rw","nosuid","nodev","noexec","mode=1777","size=32m"]})
        self.spec["linux"]["resources"]={"memory":{"limit":MEMORY,"swap":MEMORY},
            "cpu":{"quota":100000,"period":100000},"pids":{"limit":64}}
        self.spec["linux"]["namespaces"]=[{"type":k} for k in ("pid","network","ipc","uts","mount")]

    def command(self, args, cwd=None, capture=False, timeout=30, io=None):
        streams=io.guest() if io else {"stdin":subprocess.DEVNULL,
             "stdout":subprocess.PIPE if capture else subprocess.DEVNULL,
             "stderr":subprocess.PIPE}
        r=subprocess.run(self.prefix+args,cwd=cwd,env=HOST_ENV,**streams,timeout=timeout,check=True)
        return r.stdout

    def create(self, cid, io):
        with self.lock:
            if self.fault.is_set():
                raise RuntimeError("launcher fault")
            self.active.add(cid)
        bundle=self.work/cid
        bundle.mkdir(mode=0o700)
        spec=json.loads(json.dumps(self.spec))
        spec["linux"]["cgroupsPath"]="/ryu-checkpoint/"+cid
        (bundle/"config.json").write_text(json.dumps(spec))
        self.command(["create","--bundle",str(bundle),cid],io=io)

    def list_ids(self):
        rows=json.loads(self.command(["list","--format=json"],capture=True) or b"[]")
        # runsc emits JSON null for an empty list.
        if rows is None:
            rows=[]
        if type(rows) is not list:
            raise RuntimeError("invalid runtime list")
        return {row["id"] for row in rows}

    def clean(self,cid,io,proc=None):
        verified=False
        try:
            # A short-lived runtime teardown race is retryable only for this
            # job's exact ID. Never pretend a nonzero delete was successful.
            for attempt in range(3):
                try:
                    self.command(["delete","--force",cid],timeout=10)
                    if cid in self.list_ids():
                        raise RuntimeError("sandbox still present")
                    group=Path("/sys/fs/cgroup/ryu-checkpoint")/cid
                    if group.exists():
                        raise RuntimeError("job cgroup still present")
                    verified=True
                    break
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired,RuntimeError) as e:
                    detail=getattr(e,"stderr",None)
                    print("CHECKPOINT_DELETE_RETRY",cid,attempt+1,type(e).__name__,
                          (detail or b"").decode("utf-8","replace")[:400],flush=True)
                    if attempt<2:
                        time.sleep(.1*(attempt+1))
            if not verified:
                raise RuntimeError("sandbox removal or cgroup cleanup not verified")
        except BaseException:
            self.fault.set()
            raise
        finally:
            io.close()
            if proc:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                    self.fault.set()
        # Only our operator-created bundle; never follow guest-controlled paths.
        try:
            (self.work/cid/"config.json").unlink()
            (self.work/cid).rmdir()
            with self.lock:
                self.active.discard(cid)
        except BaseException:
            self.fault.set()
            raise

    def prepare_template(self):
        cid="ryu-template-"+uuid.uuid4().hex
        io=Streams()
        try:
            self.create(cid,io)
            self.command(["start",cid],io=io)
            io.close_guest_ends()
            collect_ready(io)
            self.command(["checkpoint","--image-path",str(self.snapshot),"--compression=none",cid])
        except Exception:
            # This template has no tenant data. Preserve bounded startup errors
            # from the gVisor CLI without blocking on an open pipe.
            os.set_blocking(io.rerr,False)
            try:
                error=os.read(io.rerr,8192)
            except BlockingIOError:
                error=b""
            print("CHECKPOINT_TEMPLATE_ERROR",error.decode("utf-8","replace"),flush=True)
            raise
        finally:
            self.clean(cid,io)
        if not self.snapshot.is_dir() or not any(self.snapshot.iterdir()):
            raise RuntimeError("checkpoint missing")
        # Guarded by private/0700, no guest or API process can reach the files.

    def running(self,cid,proc):
        end=time.monotonic()+20
        while time.monotonic()<end:
            if proc.poll() is not None:
                raise RuntimeError("restore ended before dispatch")
            state=json.loads(self.command(["state",cid],capture=True,timeout=10))
            if state["status"]=="running":
                return state
            time.sleep(.01)
        raise TimeoutError("restore readiness")

    def limits(self,cid,state):
        """Verify effective host cgroup v2 boundaries before passing any code."""
        pid=state.get("pid")
        if type(pid) is not int or pid<2:
            raise RuntimeError("invalid runtime pid")
        entries=Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        names=[row.split(":",2)[2] for row in entries if row.startswith("0::")]
        if len(names)!=1:
            raise RuntimeError("cgroup v2 required")
        root=Path("/sys/fs/cgroup")
        path=(root/names[0].lstrip("/")).resolve()
        if not path.is_relative_to(root) or cid not in path.parts:
            raise RuntimeError("job not in unique cgroup")
        parents=[p for p in (path,*path.parents) if p.is_relative_to(root) and cid in p.parts]
        def numeric(name,maximum):
            for p in parents:
                f=p/name
                if f.exists():
                    v=f.read_text().strip()
                    if v!="max" and int(v)<=maximum:
                        return p
            raise RuntimeError("missing effective "+name)
        memory=numeric("memory.max",MEMORY)
        numeric("memory.swap.max",0)
        numeric("pids.max",64)
        cpu_ok=False
        for p in parents:
            if (p/"cpu.max").exists():
                quota, period=(p/"cpu.max").read_text().split()
                cpu_ok |= quota!="max" and int(quota)<=int(period)
        if not cpu_ok:
            raise RuntimeError("missing effective CPU quota")
        return memory/"memory.events"

    @staticmethod
    def oom_count(events):
        return int(dict(row.split() for row in events.read_text().splitlines()).get("oom_kill","0"))

    def execute(self,data,input_data,timeout_ms):
        if self.fault.is_set():
            raise RuntimeError("launcher fault")
        cid="ryu-job-"+uuid.uuid4().hex
        started=time.monotonic()
        io=Streams()
        proc=None
        result=None
        try:
            self.create(cid,io)
            proc=subprocess.Popen(self.prefix+["restore","--image-path",str(self.snapshot),cid],
                                  env=HOST_ENV,**io.guest())
            io.close_guest_ends()
            state=self.running(cid,proc)
            events=self.limits(cid,state)
            oom_before=self.oom_count(events)
            prepared=time.monotonic()
            frame=os.urandom(32)+struct.pack("!I",len(data))+data+input_data
            reason,exit_code,out,err,sent=bounded_io(io,proc,frame,timeout_ms/1000)
            ended=time.monotonic()
            if reason=="timeout":
                verdict="time_limit_exceeded"; exit_code=None
            elif reason=="output_limit":
                verdict="output_limit_exceeded"; exit_code=None
            elif exit_code is None or sent<36+len(data) and exit_code==0:
                raise RuntimeError("incomplete dispatch")
            elif exit_code==0:
                verdict="success"
            elif self.oom_count(events)>oom_before:
                verdict="memory_limit_exceeded"
            else:
                verdict="runtime_error"
            result={"id":cid,"verdict":verdict,"exit_code":exit_code,
                "stdout":out.decode("utf-8","replace"),"stderr":err.decode("utf-8","replace"),
                "output_truncated":reason=="output_limit","queue_ms":0,
                "execution_mode":"checkpoint","ml_preloaded":True,"runtime":"ml",
                "sandbox_runtime":"runsc","prepare_ms":int((prepared-started)*1000),
                "elapsed_ms":int((ended-prepared)*1000),"inspect_ms":0,"cleanup_ms":0,"end_to_end_ms":0}
        finally:
            finish=time.monotonic()
            self.clean(cid,io,proc)
        result["cleanup_ms"]=int((time.monotonic()-finish)*1000)
        result["end_to_end_ms"]=int((time.monotonic()-started)*1000)
        return result


def execute_job(launch, data, input_data, timeout_ms):
    """Return the reply only after cleanup and release of the worker permit."""
    if launch.fault.is_set():
        return "unavailable", None
    if not launch.jobs.acquire(blocking=False):
        return "busy", None
    try:
        result = launch.execute(data, input_data, timeout_ms)
        return "ok", result
    except Exception as e:
        # Keep the API error generic; operator diagnostics never include
        # source code, user stdin or the service token.
        launch.fault.set()
        detail = getattr(e, "stderr", None)
        print("CHECKPOINT_FAILURE", type(e).__name__, str(e)[:200],
              (detail or b"").decode("utf-8", "replace")[:400], flush=True)
        return "unavailable", None
    finally:
        # Rust can release its corresponding worker as soon as the reply
        # arrives. Release our permit *before* writing the response: otherwise
        # the next admitted job can race the finally block and get false Busy.
        launch.jobs.release()


def serve(args):
    state=trusted_path(args.state)
    if os.geteuid()!=0 or args.client_uid<=0 or args.client_gid<0 or not 1<=args.workers<=4:
        raise ValueError("root launcher and non-root authorized UID, 1–4 workers required")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}",args.image_id):
        raise ValueError("operator-approved image ID required")
    # The image ID is an operator attestation; the rootfs must be provisioned
    # from that image under private/ by the trusted deployment process.
    launch=Launcher(state,args.workers)
    launch.prepare_template()
    path=state/"launcher.sock"
    stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set())
    signal.signal(signal.SIGINT,lambda *_:stop.set())
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    server.bind(str(path))
    os.chown(path,0,args.client_gid)
    os.chmod(path,0o660)
    server.listen(args.workers+4)
    server.settimeout(.25)
    connections=threading.BoundedSemaphore(args.workers+4)
    threads=set()
    lock=threading.Lock()

    def handle(conn):
        try:
            with conn:
                _,uid,_=struct.unpack("3i",conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                if uid!=args.client_uid:
                    return
                try:
                    req=read_request(conn)
                    if req=={"op":"health"}:
                        send(conn,"unavailable" if launch.fault.is_set() else "ok")
                        return
                    if type(req) is not dict or set(req)!={"op","request"} or req["op"]!="execute":
                        raise Invalid()
                    data,input_data,timeout_ms=validate_request(req["request"])
                except Invalid:
                    send(conn,"invalid")
                    return
                status, result = execute_job(launch, data, input_data, timeout_ms)
                send(conn, status, result)
        except (OSError,TimeoutError):
            # Client disconnect does not interrupt launch.execute or clean.
            pass
        finally:
            connections.release()
            with lock:
                threads.discard(threading.current_thread())

    (launch.private/"launcher.pid").write_text(str(os.getpid()))
    print("CHECKPOINT_LAUNCHER_READY",args.image_id,flush=True)
    try:
        while not stop.is_set():
            try:
                conn,_=server.accept()
            except socket.timeout:
                continue
            if not connections.acquire(blocking=False):
                conn.close()
                continue
            thread=threading.Thread(target=handle,args=(conn,))
            with lock:
                threads.add(thread)
                thread.start()
    finally:
        server.close()
        path.unlink()
        with lock:
            pending=list(threads)
        for thread in pending:
            thread.join()
        if launch.list_ids() or launch.active or launch.fault.is_set():
            raise RuntimeError("launcher cleanup uncertain")
        print("CHECKPOINT_LAUNCHER_CLEANUP_OK",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--state",required=True,type=Path)
    p.add_argument("--image-id",required=True)
    p.add_argument("--client-uid",required=True,type=int)
    p.add_argument("--client-gid",required=True,type=int)
    p.add_argument("--workers",type=int,default=2)
    serve(p.parse_args())
