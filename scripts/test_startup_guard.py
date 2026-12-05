import os
import fcntl
import json
import signal
import subprocess
from pathlib import Path

def docker(*args):
    return subprocess.check_output(
        ["docker", *args], text=True
    ).strip()

def managed():
    return set(docker(
        "ps", "-aq", "--no-trunc", "--filter", "label=ryu.managed=true"
    ).split())

assert not managed(), "Stop Ryū and reconcile existing containers first"

metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--format-version", "1"],
    text=True
))

binary = Path(metadata["target_directory"]) / "release/ryu"
assert binary.is_file(), "Build the release binary first"

env = dict(os.environ, RUST_LOG="info")

def expect_blocked(message):
    with subprocess.Popen(
        [str(binary), "serve"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGINT)
            process.communicate(timeout=30)
            raise AssertionError("Startup was not blocked")

        assert process.returncode != 0, output
        assert message in output, output

lock_path = Path.home() / ".local/share/Ryu/daemon.lock"
lock_path.parent.mkdir(parents=True, exist_ok=True)

with lock_path.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    expect_blocked("Ryū process lock unavailable")
    assert not managed()
    print("PASS: concurrent instance rejected")

fixture = docker(
    "create",
    "--pull", "never",
    "--runtime", "runsc",
    "--network", "none",
    "--label", "ryu.managed=true",
    env["RYU_MULTI_PYTHON_IMAGE"],
    "python", "-c", "pass"
)

try:
    expect_blocked("startup blocked: existing Ryū-managed containers")
    assert managed() == {fixture}, "Unexpected additional containers"
    print("PASS: orphan blocks startup")
    print("PASS: no additional managed containers created")
finally:
    docker("rm", fixture)

assert not managed()
print("PASS: fixture cleanup complete")
