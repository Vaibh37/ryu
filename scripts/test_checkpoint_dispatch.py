#!/usr/bin/env python3
"""CI-only validation of one-shot checkpoint dispatch over isolated stdio.

This is not a production launcher. Only the fixed test cases below are run,
on a disposable Linux CI VM, under a private mount namespace.
"""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import selectors
import struct
import subprocess
import time
import uuid

from benchmark_checkpoint_prototype import ENV, hash_tree, run

BOOTSTRAP = r"""
import os, random, struct, sys, types
import numpy as np
import torch
assert torch.version.cuda is None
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rootfs", required=True, type=Path)
    p.add_argument("--workspace", required=True, type=Path)
    args = p.parse_args()
    top = args.workspace.resolve()
    rootfs = args.rootfs.resolve()
    if os.geteuid() != 0 or top.stat().st_uid != 0 or any(top.iterdir()):
        raise SystemExit("requires empty root-owned disposable workspace")
    if not (rootfs/"usr/local/bin/python").exists():
        raise SystemExit("approved OCI rootfs required")
    bundle = top/"bundle"
    bundle.mkdir()
    run(["runsc", "spec", "--", "/usr/local/bin/python"], cwd=bundle)
    spec = json.loads((bundle/"config.json").read_text())
    spec["root"] = {"path": str(rootfs), "readonly": True}
    spec["process"].update({
        "terminal": False, "args": ["/usr/local/bin/python", "-I", "-B", "-u", "-c", BOOTSTRAP],
        "env": ENV, "cwd": "/tmp", "user": {"uid": 65534, "gid": 65534},
        "noNewPrivileges": True,
        "capabilities": {name: [] for name in ("bounding","effective","inheritable","permitted","ambient")},
        "rlimits": [{"type":"RLIMIT_NOFILE","hard":64,"soft":64},
                    {"type":"RLIMIT_CORE","hard":0,"soft":0}],
    })
    spec["mounts"] = [m for m in spec["mounts"] if m["destination"] != "/tmp"]
    assert not any(m.get("type") == "bind" or "bind" in m.get("options",[]) for m in spec["mounts"])
    spec["mounts"].append({"destination":"/tmp","type":"tmpfs","source":"tmpfs",
        "options":["rw","nosuid","nodev","noexec","mode=1777","size=32m"]})
    spec["linux"]["resources"] = {"memory":{"limit":1073741824,"swap":1073741824},
        "cpu":{"quota":100000,"period":100000},"pids":{"limit":64}}
    spec["linux"]["namespaces"] = [{"type":n} for n in ("pid","network","ipc","uts","mount")]
    prefix = ["runsc","--root", str(top/"runtime"),"--network=none",
              "--restore-spec-validation=enforce", "--debug-log",str(top/"runsc.log")]
    snapshot = top/"snapshot"
    live = set()

    def control(*cmd, capture=False, timeout=30):
        return run(prefix+list(cmd), capture=capture, timeout=timeout)

    def create(io):
        cid = "ryu-dispatch-"+uuid.uuid4().hex
        live.add(cid)
        spec["linux"]["cgroupsPath"] = "/ryu-checkpoint/"+cid
        (bundle/"config.json").write_text(json.dumps(spec))
        subprocess.run(prefix+["create","--bundle",str(bundle),cid],
                       **io.guest(), check=True, timeout=30)
        return cid

    def delete(cid):
        control("delete","--force",cid)
        live.discard(cid)

    def clean(cid, io, proc=None):
        try:
            delete(cid)
        finally:
            io.close()
            if proc:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                # No attached CLI processes remain.
                assert proc.poll() is not None
        assert not json.loads(control("list","--format=json",capture=True) or "[]")

    def restore(code, stdin=b"", limit=3, malformed=None):
        started = time.monotonic()
        io = Streams()
        cid = None
        proc = None
        try:
            cid = create(io)
            proc = subprocess.Popen(prefix+["restore","--image-path",str(snapshot),cid],
                                    **io.guest())
            io.close_guest_ends()
            deadline = time.monotonic()+20
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("restore terminated before readiness")
                state = json.loads(control("state",cid,capture=True,timeout=15))
                if state["status"] == "running":
                    break
                time.sleep(.01)
            else:
                raise TimeoutError("restore never reached running")
            raw = code.encode()
            assert 0 < len(raw) <= 65536 and len(stdin) <= 65536
            frame = os.urandom(32)+struct.pack("!I",len(raw))+raw+stdin
            if malformed is not None:
                frame = malformed
            outcome = bounded_io(io, proc, frame, limit)
            return outcome, round((time.monotonic()-started)*1000,2)
        finally:
            if cid is not None:
                clean(cid, io, proc)
            else:
                io.close()

    try:
        io = Streams()
        cid = create(io)
        try:
            subprocess.run(prefix+["start",cid], **io.guest(), check=True, timeout=30)
            io.close_guest_ends()
            collect_ready(io)
            control("checkpoint","--image-path",str(snapshot),"--compression=none",cid)
        finally:
            clean(cid,io)
        before = hash_tree(snapshot)
        assert before
        observed = []
        def case(name, source, stdin=b"", timeout=3, check=None, malformed=None):
            (reason, exit_code, out, err, sent), elapsed = restore(source,stdin,timeout,malformed)
            print("DISPATCH_CASE",name,reason,exit_code,elapsed,
                  "stdout",repr(out[:160]),"stderr",repr(err[:160]),flush=True)
            assert check(reason,exit_code,out,err,sent), name
            observed.append({"name":name,"ms":elapsed})
            return out

        def ok(expected):
            return lambda reason, ec, out, err, sent: reason=="exited" and ec==0 and out==expected
        case("torch", "import torch; x=torch.tensor([1.,2.,3.],requires_grad=True); (x*x).sum().backward();print(x.grad.tolist())",
             check=ok(b"[2.0, 4.0, 6.0]\n"))
        case("stdin_stdout_stderr","import sys; print(sys.stdin.read(),end=''); print('diagnostic',file=sys.stderr)",
             b"unique-input\n",check=lambda r,e,o,err,s:r=="exited" and e==0 and o==b"unique-input\n" and b"diagnostic" in err)
        case("write_private_state","from pathlib import Path; Path('/tmp/user-marker').write_text('job-a'); print('written')",
             check=ok(b"written\n"))
        case("fresh_state","from pathlib import Path; assert not Path('/tmp/user-marker').exists(); print('clean')",check=ok(b"clean\n"))
        case("filesystem_and_network", """import os,socket,pathlib
assert os.getuid()==65534 and os.getgid()==65534
status=dict(line.split(':',1) for line in pathlib.Path('/proc/self/status').read_text().splitlines() if ':' in line)
assert int(status['CapEff'].strip(),16)==0
assert status['NoNewPrivs'].strip()=='1'
assert not pathlib.Path('/var/run/docker.sock').exists()
try:
    pathlib.Path('/usr/local/bin/ryu-probe').write_text('x')
except OSError: pass
else: raise AssertionError('rootfs writable')
s=socket.socket()
s.settimeout(.3)
try: s.connect(('192.0.2.1',80))
except OSError: pass
else: raise AssertionError('network enabled')
print('isolated')""",check=ok(b"isolated\n"))
        random_values = []
        for i in range(4):
            out=case("rng_"+str(i),"import random,numpy as np,torch,os;print(random.getrandbits(64),int(np.random.randint(0,2**31)),torch.randint(0,2**31,(1,)).item(),os.urandom(16).hex())",
                     check=lambda r,e,o,err,s:r=="exited" and e==0 and len(o.split())==4)
            random_values.append(out.split())
        for pos in range(4):
            assert len({row[pos] for row in random_values})==4, f"repeated RNG stream {pos}"
        case("nonzero_exit","raise ValueError('fixed-test-error')",
             check=lambda r,e,o,err,s:r=="exited" and e!=0 and b"fixed-test-error" in err)
        case("bad_frame","pass",malformed=b"\0"*33,
             check=lambda r,e,o,err,s:r=="exited" and e!=0)
        case("deadline","while True: pass",timeout=.3,
             check=lambda r,e,o,err,s:r=="timeout")
        case("output_limit","while True: print('x'*8192)",timeout=3,
             check=lambda r,e,o,err,s:r=="output_limit" and len(o)+len(err)==OUTPUT_LIMIT)
        case("after_failures","print(42)",check=ok(b"42\n"))
        assert hash_tree(snapshot)==before, "trusted snapshot changed"
        print("DISPATCH_RESULT",json.dumps({"passed":len(observed),"tests":observed}),flush=True)
    except BaseException:
        log=top/"runsc.log"
        if log.is_file():
            print(log.read_text(errors="replace")[-14000:],flush=True)
        raise
    finally:
        for cid in tuple(live):
            delete(cid)
        assert not json.loads(control("list","--format=json",capture=True) or "[]")
        print("DISPATCH_SANDBOX_CLEANUP_OK",flush=True)


if __name__ == "__main__":
    main()
