import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8090"
TOKEN = os.environ["RYU_API_TOKEN"]

env = dict(
    os.environ,
    RYU_PROFILE="multi",
    RYU_WORKERS="2",
    RYU_MULTI_PYTHON_POOL="2",
    RYU_MULTI_NUMPY_POOL="2",
    RYU_MULTI_TORCH_POOL="2",
    RUST_LOG="info"
)

def docker(*args):
    return subprocess.check_output(
        ["docker", *args], text=True
    ).strip()

def managed():
    return set(docker(
        "ps", "-aq", "--no-trunc",
        "--filter", "label=ryu.managed=true"
    ).split())

def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={
            "Authorization": "Bearer " + TOKEN,
            "Content-Type": "application/json"
        }
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)

assert not managed(), "Existing containers detected; aborting"

with socket.socket() as sock:
    assert sock.connect_ex(("127.0.0.1", 8090)) != 0, \
        "Another server is running"

metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--format-version", "1"],
    text=True
))

binary = Path(metadata["target_directory"]) / "release/ryu"

assert binary.is_file()

def wait_ready(pro):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        assert pro.poll() is None, "Server exited during startup"
        try:
            stats = request("/v1/stats")
            if all(
                pool["warm_ready"] == 2
                for pool in stats["pools"].values()
            ):
                assert stats["cleanup_uncertain"] is False
                return
        except OSError:
            pass
        time.sleep(1)
    raise AssertionError("Startup timed out")

with tempfile.TemporaryFile(mode="w+") as log:
    pro = subprocess.Popen(
        [str(binary), "serve"],
        env=env, stdout=log, stderr=log
    )

    try:
        wait_ready(pro)
        original = managed()
        assert len(original) == 6
        print("PASS: six standby containers ready")

        pro.kill()
        pro.wait(timeout=10)
        assert pro.returncode == -signal.SIGKILL
        print("PASS: real SIGKILL simulated")

        orphans = managed()
        assert orphans
        assert orphans <= original
        print("Orphans detected:", len(orphans))

        recovery = subprocess.run(
            [str(binary), "serve"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30
        )

        assert recovery.returncode != 0
        assert "startup blocked: existing Ryū-managed containers" in (
            recovery.stdout + recovery.stderr
        )
        assert managed() == orphans
        print("PASS: crash restart blocked")
        print("PASS: no orphan accumulation")

        # Remove only containers created by this test.
        docker("rm", "-f", *sorted(orphans))
        assert not managed()
        print("PASS: known test orphans reconciled")

        pro = subprocess.Popen(
            [str(binary), "serve"],
            env=env, stdout=log, stderr=log
        )
        wait_ready(pro)

        result = request("/v1/execute/python", {
            "code": "print(42)",
            "memory_mib": 256,
            "timeout_ms": 3000
        })

        assert result["verdict"] == "success"
        assert result["stdout"].strip() == "42"
        assert result["sandbox_runtime"] == "runsc"
        print("PASS: execution recovered using gVisor")

        pro.terminate()
        pro.wait(timeout=60)

        assert pro.returncode == 0
        assert not managed()

        print("PASS: graceful SIGTERM shutdown")
        print("PASS: zero remaining managed containers")

    finally:
        if pro.poll() is None:
            pro.send_signal(signal.SIGINT)
            pro.wait(timeout=60)
