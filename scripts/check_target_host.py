#!/usr/bin/env python3
"""Read-only candidate-host preflight. Passing is not deployment authorization."""
import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


def run(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
        return result.returncode == 0, result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return False, ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-memory-mib", type=int, default=8192,
                        help="Minimum staging RAM; combined services require a separate capacity review")
    parser.add_argument("--min-cpus", type=int, default=4)
    args = parser.parse_args()
    if args.min_memory_mib < 8192 or args.min_cpus < 2:
        parser.error("Refusing to reduce minimum staging limits below 8192 MiB / 2 CPUs")
    checks = {}
    checks["linux"] = platform.system() == "Linux"
    # x86_64 is the currently tested checkpoint architecture; ARM builds need
    # their own wheel, snapshot, and target-host compatibility validation.
    checks["matched_ci_architecture"] = platform.machine() == "x86_64"
    checks["kernel_5_6_or_later"] = tuple(int(x) for x in platform.release().split("-")[0].split(".")[:2]) >= (5, 6)
    checks["cpu_capacity"] = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 0) >= args.min_cpus
    try:
        memory = int(next(row.split()[1] for row in Path("/proc/meminfo").read_text().splitlines() if row.startswith("MemTotal:"))) // 1024
    except (OSError, ValueError, StopIteration, IndexError):
        memory = 0
    checks["memory_capacity"] = memory >= args.min_memory_mib
    try:
        controllers = set(Path("/sys/fs/cgroup/cgroup.controllers").read_text().split())
    except OSError:
        controllers = set()
    checks["cgroup_v2_controllers"] = {"cpu", "memory", "pids"} <= controllers
    checks["swap_controller"] = Path("/sys/fs/cgroup/memory.swap.max").exists() or (
        "memory" in controllers and any(Path("/sys/fs/cgroup").glob("*/memory.swap.max")))
    checks["mount_namespace_tool"] = shutil.which("unshare") is not None
    docker_ok, runtime = run("docker", "info", "--format", "{{json .Runtimes}}")
    try:
        checks["docker_runsc_registered"] = docker_ok and "runsc" in json.loads(runtime)
    except (ValueError, TypeError):
        checks["docker_runsc_registered"] = False
    ok, version = run("runsc", "--version")
    checks["pinned_runsc"] = ok and bool(version.splitlines()) and version.splitlines()[0].strip() == "runsc version release-20261123.2"
    ok, out = run("docker", "ps", "-aq", "--filter", "label=ryu.managed=true")
    checks["no_existing_managed_containers"] = ok and not out
    checks["operator_not_root"] = os.geteuid() != 0
    clear = all(checks.values())
    print(json.dumps({"architecture": platform.machine(), "kernel": platform.release(),
                      "memory_mib": memory, "checks": checks, "preflight_pass": clear,
                      "scope": "Read-only preflight, not a security certification or deployment approval."}, indent=2))
    return 0 if clear else 1


if __name__ == "__main__":
    raise SystemExit(main())
