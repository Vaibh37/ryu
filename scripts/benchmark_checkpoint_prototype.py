#!/usr/bin/env python3
"""Disposable raw-runsc checkpoint experiment; trusted fixed code only.

Not an execution backend. Run on an isolated Linux CI VM as root; no user
programs, no secrets, no host mounts exposed to the guest.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from contextlib import nullcontext
import time
import uuid

BOOTSTRAP = r"""
import os, time, pathlib, json
import numpy as np
import torch
assert torch.version.cuda is None
p = pathlib.Path('/tmp')
(p/'ready').write_text('ready')
while not (p/'go').exists():
    time.sleep(.01)
task = (p/'go').read_text()
if task == 'attention':
    q = torch.tensor([[[[1., 0.], [0., 1.]]]])
    result = float(torch.nn.functional.scaled_dot_product_attention(q, q, q).sum())
elif task == 'autograd':
    x = torch.tensor([1.,2.,3.], requires_grad=True)
    (x*x).sum().backward()
    result = x.grad.tolist()
else:
    raise ValueError('unexpected synthetic task')
(p/'result.tmp').write_text(json.dumps(result))
os.replace(p/'result.tmp', p/'result')
(p/'previous-job').write_text('must not appear in a fresh restore')
while True:
    time.sleep(1)
"""

ENV = [
    "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp", "XDG_CACHE_HOME=/tmp/.cache",
    "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
    "BLIS_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1",
]


def run(args, *, cwd=None, capture=False, timeout=60):
    # Avoid capturing the root process's inherited stdout/stderr on create.
    target = subprocess.PIPE if capture else subprocess.DEVNULL
    result = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=target, stderr=target, text=True,
                            timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{args[:5]} exited {result.returncode}: {result.stderr}")
    return result.stdout


def summary(samples):
    return {"samples": len(samples), "p50_ms": round(statistics.median(samples), 2),
            "p95_ms": round(sorted(samples)[math.ceil(.95*len(samples))-1], 2),
            "mean_ms": round(statistics.mean(samples), 2),
            "min_ms": round(min(samples), 2), "max_ms": round(max(samples), 2)}


def hash_tree(path):
    result = {}
    for f in sorted(path.rglob("*")):
        if f.is_file():
            with f.open("rb") as stream:
                result[str(f.relative_to(path))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rootfs", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--pairs", type=int, default=8)
    args = ap.parse_args()
    rootfs = args.rootfs.resolve()
    if os.geteuid() != 0 or not (rootfs / "usr/local/bin/python").exists():
        raise SystemExit("requires a disposable root-owned OCI rootfs")
    if not 2 <= args.pairs <= 20:
        raise SystemExit("pairs must be 2–20")
    # The supervising process owns the temporary directory and removes it
    # after this private mount namespace exits, not while it is still alive.
    workspace = args.workspace.resolve()
    if not workspace.is_dir() or any(workspace.iterdir()) or workspace.stat().st_uid != 0:
        raise SystemExit("workspace must be an empty, root-owned disposable directory")
    with nullcontext(workspace) as top:
        bundle = top / "bundle"
        bundle.mkdir()
        # Absolute rootfs path is the same approved immutable test image for all runs.
        run(["runsc", "spec", "--", "/usr/local/bin/python"], cwd=bundle)
        spec = json.loads((bundle / "config.json").read_text())
        spec["root"] = {"path": str(rootfs), "readonly": True}
        spec["process"].update({
            "terminal": False,
            "args": ["/usr/local/bin/python", "-I", "-B", "-u", "-c", BOOTSTRAP],
            "env": ENV, "cwd": "/tmp",
            "user": {"uid": 65534, "gid": 65534},
            "noNewPrivileges": True,
            "capabilities": {name: [] for name in (
                "bounding", "effective", "inheritable", "permitted", "ambient")},
            "rlimits": [{"type": "RLIMIT_NOFILE", "hard": 64, "soft": 64},
                        {"type": "RLIMIT_CORE", "hard": 0, "soft": 0}],
        })
        spec["mounts"] = [m for m in spec["mounts"] if m["destination"] != "/tmp"]
        spec["mounts"].append({"destination": "/tmp", "type": "tmpfs",
                               "source": "tmpfs",
                               "options": ["rw", "nosuid", "nodev", "noexec", "mode=1777", "size=32m"]})
        spec["linux"]["resources"] = {
            "memory": {"limit": 1073741824, "swap": 1073741824},
            "cpu": {"quota": 100000, "period": 100000},
            "pids": {"limit": 64},
        }
        # No external network and no host namespace or bind mounts.
        spec["linux"]["namespaces"] = [
            {"type": name} for name in ("pid", "network", "ipc", "uts", "mount")
        ]
        prefix = ["runsc", "--root", str(top/"runtime"), "--network=none",
                  "--debug-log", str(top/"runsc.log")]
        snapshot = top / "snapshot"
        live = set()

        def call(*cmd, capture=False, timeout=60):
            return run(prefix + list(cmd), capture=capture, timeout=timeout)

        def create():
            cid = "ryu-probe-" + uuid.uuid4().hex
            live.add(cid)
            spec["linux"]["cgroupsPath"] = "/ryu-checkpoint/" + cid
            (bundle/"config.json").write_text(json.dumps(spec))
            call("create", "--bundle", str(bundle), cid)
            return cid

        def guest(cid, script):
            return call("exec", "--user", "65534:65534", cid, "/bin/sh", "-ec", script,
                        capture=True, timeout=45)

        def delete(cid):
            call("delete", "--force", cid)
            live.discard(cid)

        def wait_ready(cid):
            guest(cid, "until test -f /tmp/ready; do sleep .02; done")

        def case(kind, task):
            started = time.monotonic()
            cid = create()
            restore_process = None
            restore_log = None
            try:
                if kind == "cold":
                    call("start", cid)
                    wait_ready(cid)
                else:
                    # runsc restore may stay attached until init exits. Observe
                    # the state transition rather than waiting for that process.
                    restore_log = (top/"restore-command.log").open("wb")
                    restore_process = subprocess.Popen(
                        prefix + ["restore", "--image-path", str(snapshot), cid],
                        stdin=subprocess.DEVNULL, stdout=restore_log, stderr=restore_log)
                    deadline = time.monotonic()+30
                    while time.monotonic() < deadline:
                        if restore_process.poll() not in (None, 0):
                            raise RuntimeError("restore command failed")
                        state = json.loads(call("state", cid, capture=True, timeout=15))
                        if state["status"] == "running":
                            break
                        time.sleep(.01)
                    else:
                        raise TimeoutError("restored sandbox not running")
                    wait_ready(cid)
                ready = time.monotonic()
                expected = {"attention": 2.0, "autograd": [2.0, 4.0, 6.0]}[task]
                # template contains no prior task; check both files before entering.
                output = guest(cid, "test ! -e /tmp/previous-job; test ! -e /tmp/go; "
                               "test ! -e /tmp/result; printf %s " + task + " > /tmp/go.tmp; "
                               "mv /tmp/go.tmp /tmp/go; "
                               "until test -f /tmp/result && test -f /tmp/previous-job; do sleep .02; done; "
                               "cat /tmp/result")
                result = json.loads(output)
                assert (abs(result-expected)<1e-5 if isinstance(expected, float) else result==expected), result
                ended = time.monotonic()
            finally:
                try:
                    delete(cid)
                finally:
                    if restore_process is not None:
                        try:
                            restore_process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            restore_process.kill()
                            restore_process.wait(timeout=5)
                    if restore_log is not None:
                        restore_log.close()
            return {"ready_ms": (ready-started)*1000, "result_ms": (ended-started)*1000,
                    "total_ms": (time.monotonic()-started)*1000}

        try:
            cid = create()
            call("start", cid)
            wait_ready(cid)
            guest(cid, "test ! -e /tmp/go; test ! -e /tmp/previous-job")
            started = time.monotonic()
            call("checkpoint", "--image-path", str(snapshot), "--compression=none", cid)
            save_ms = (time.monotonic()-started)*1000
            delete(cid)
            before = hash_tree(snapshot)
            assert before, "empty snapshot"
            size = sum(f.stat().st_size for f in snapshot.rglob("*") if f.is_file())
            # Warm host disk cache once for both approaches and alternate order.
            case("cold", "attention")
            case("restore", "attention")
            rows = {"cold": [], "restore": []}
            for i in range(args.pairs):
                task = ("attention", "autograd")[i % 2]
                for kind in (("cold", "restore") if i%2==0 else ("restore", "cold")):
                    sample = case(kind, task)
                    rows[kind].append(sample)
                    print("CHECKPOINT_SAMPLE", kind, task, json.dumps(sample), flush=True)
            assert hash_tree(snapshot) == before, "template snapshot was modified"
            result = {"checkpoint_ms": round(save_ms, 2), "snapshot_bytes": size,
                      "jobs": args.pairs*2, "successes": args.pairs*2,
                      "modes": {mode: {key: summary([r[key] for r in records])
                                       for key in ("ready_ms", "result_ms", "total_ms")}
                                for mode, records in rows.items()}}
            args.output.write_text(json.dumps(result, indent=2))
            print("CHECKPOINT_RESULT", json.dumps(result), flush=True)
        except BaseException:
            for log in (top/"restore-command.log", top/"runsc.log"):
                if log.is_file():
                    print(log.read_text(errors="replace")[-16000:], flush=True)
            raise
        finally:
            for cid in tuple(live):
                delete(cid)
            # All sandboxes in the experiment's private runsc root must be gone.
            assert not json.loads(call("list", "--format=json", capture=True) or "[]")
            # Each runsc invocation can stack a bind mount at the state
            # root. Unmount *all* layers, only the exact private path.
            # The CI process also runs in a private mount namespace.
            target = str(top/"runtime")
            def mounts_at_target():
                return sum(line.split()[4] == target for line in
                           Path("/proc/self/mountinfo").read_text().splitlines())
            for _ in range(128):
                if not mounts_at_target():
                    break
                run(["umount", target])
            assert not mounts_at_target(), "private runtime mount still present"
            print("CHECKPOINT_SANDBOX_CLEANUP_OK", flush=True)


if __name__ == "__main__":
    main()
