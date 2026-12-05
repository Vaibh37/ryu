"""Measure authenticated local Ryū health overhead independently of guest execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import time

from http_client import request_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8090")
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not 1 <= args.jobs <= 1000 or not 1 <= args.concurrency <= 16:
        p.error("jobs must be 1–1000 and concurrency 1–16")
    base = args.url.rstrip("/")

    def sample(_):
        start = time.perf_counter()
        response = request_json(base + "/health", timeout=60)
        elapsed = (time.perf_counter() - start) * 1000
        if response.get("status") != "ok":
            raise RuntimeError("Service is unhealthy")
        return elapsed, response.get("version")

    # Abort on an unhealthy state before any measurements.
    before = request_json(base + "/v1/stats", timeout=15)
    if before.get("cleanup_uncertain") is not False:
        raise RuntimeError("Cleanup is uncertain")
    sample(None)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        samples = list(executor.map(sample, range(args.jobs)))
    duration = time.perf_counter() - start
    after = request_json(base + "/v1/stats", timeout=15)
    if after.get("cleanup_uncertain") is not False:
        raise RuntimeError("Cleanup is uncertain")
    versions = {version for _, version in samples}
    if len(versions) != 1 or None in versions:
        raise RuntimeError("Service version changed or is missing")
    for key in ("docker_control", "sandbox_runtime", "runtime_profile", "workers"):
        if before.get(key) != after.get(key):
            raise RuntimeError("Service configuration changed")
    values = sorted(elapsed for elapsed, _ in samples)
    report = {
        "version": next(iter(versions)),
        "docker_control": before.get("docker_control"),
        "sandbox_runtime": before.get("sandbox_runtime"),
        "profile": before.get("runtime_profile"),
        "jobs": args.jobs,
        "concurrency": args.concurrency,
        "p50_ms": round(statistics.median(values), 3),
        "p95_ms": round(values[math.ceil(len(values) * .95)-1], 3),
        "requests_per_second": round(args.jobs / duration, 3),
    }
    output = json.dumps(report, indent=2) + "\n"
    print(output, end="")
    if args.output:
        args.output.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
