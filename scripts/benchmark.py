"""Measure actual Ryu latency, throughput and warm-container hit rate."""
import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.error
from http_client import request_json


def distribution(values):
    values = sorted(values)
    if not values:
        return {"p50_ms": None, "p95_ms": None}
    rank = max(0, (95 * len(values) + 99) // 100 - 1)
    return {
        "p50_ms": round(statistics.median(values), 2),
        "p95_ms": round(values[rank], 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8090/v1/execute")
    parser.add_argument("--jobs", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--output", help="Optional JSON report path")
    parser.add_argument("--expect-version", help="Abort if the actual running API version differs")
    parser.add_argument("--expect-workers", type=int, help="Require this active job limit")
    parser.add_argument("--expect-pool", type=int, help="Require this standby pool target")
    parser.add_argument("--expect-control", choices=("api", "cli"), help="Abort if the server uses a different control transport")
    parser.add_argument("--require-warm", action="store_true", help="Fail if any successful job reports a non-warm mode")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 10000 or not 1 <= args.concurrency <= 64:
        parser.error("jobs must be 1–10000; concurrency must be 1–64")
    if not 32 <= args.memory_mib <= 2048 or not 0 <= args.warmup <= 100:
        parser.error("memory-mib must be 32–2048; warmup must be 0–100")
    server_version = None
    pool_before = None
    pool_after = None
    api_base = args.url.removesuffix("/v1/execute") if args.url.endswith("/v1/execute") else None

    def read_endpoint(path):
        if api_base is None:
            return None
        return request_json(api_base + path, timeout=15)

    if api_base is not None:
        try:
            server_version = read_endpoint("/health").get("version")
        except (OSError, ValueError, urllib.error.URLError) as exc:
            parser.error(f"Ryū health check failed: {exc}")
        try:
            pool_before = read_endpoint("/v1/stats")
        except (OSError, ValueError, urllib.error.URLError):
            pass
    if args.expect_version and server_version != args.expect_version:
        parser.error(f"Expected server {args.expect_version}, got {server_version!r}; restart the correct binary.")

    expected_stats = {
        key: value for key, value in (
            ("workers", args.expect_workers),
            ("warm_target", args.expect_pool),
            ("docker_control", args.expect_control),
        ) if value is not None
    }

    def mismatches(stats):
        return [f"{key}: expected {expected!r}, got {(stats or {}).get(key)!r}"
                for key, expected in expected_stats.items()
                if (stats or {}).get(key) != expected]

    wrong = mismatches(pool_before)
    if wrong:
        parser.error("Server configuration mismatch: " + "; ".join(wrong))
    server_control = (pool_before or {}).get("docker_control")

    payload = {
        "code": "print(sum(range(10000)))",
        "memory_mib": args.memory_mib,
    }

    def submit(_):
        start = time.perf_counter()
        try:
            body = request_json(args.url, payload, timeout=90)
            if body.get("verdict") != "success" or body.get("stdout", "").strip() != "49995000":
                return None, "incorrect execution result"
            return {
                "latency_ms": (time.perf_counter() - start) * 1000,
                "mode": body.get("execution_mode", "unreported"),
                "body": body,
            }, None
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return None, str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        warmup = list(executor.map(submit, range(args.warmup)))
        if any(error is not None for _, error in warmup):
            raise SystemExit("Warmup encountered errors; refusing to benchmark.")
        start = time.perf_counter()
        outcomes = list(executor.map(submit, range(args.jobs)))
        duration = time.perf_counter() - start

    successful = [record for record, error in outcomes if error is None]
    failed = [error for _, error in outcomes if error is not None]
    modes = {}
    for mode in sorted({r["mode"] for r in successful}):
        group = [r for r in successful if r["mode"] == mode]
        modes[mode] = {"jobs": len(group), **distribution([r["latency_ms"] for r in group])}
    stages = {}
    for stage in ("queue_ms", "prepare_ms", "elapsed_ms", "inspect_ms", "cleanup_ms", "end_to_end_ms"):
        stages[stage] = distribution([
            r["body"][stage] for r in successful if isinstance(r["body"].get(stage), (int, float))
        ])
    warm = modes.get("warm", {}).get("jobs", 0)
    mode_reported = len(successful) - modes.get("unreported", {}).get("jobs", 0)
    try:
        pool_after = read_endpoint("/v1/stats")
    except (OSError, ValueError, urllib.error.URLError):
        pass
    report = {
        "server_version": server_version,
        "docker_control": server_control,
        "pool_before": pool_before,
        "pool_after": pool_after,
        "jobs": args.jobs, "concurrency": args.concurrency,
        "memory_mib": args.memory_mib, "warmup_jobs": args.warmup,
        "successes": len(successful), "failures": len(failed),
        "elapsed_seconds": round(duration, 3),
        "successful_jobs_per_second": round(len(successful) / duration, 2),
        **distribution([r["latency_ms"] for r in successful]),
        "warm_hit_rate_percent": round(100 * warm / mode_reported, 2) if mode_reported else None,
        "execution_modes": modes,
        "server_stage_ms": stages,
        "sample_errors": failed[:5],
    }
    result = json.dumps(report, indent=2)
    print(result)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result + "\n")
    wrong = mismatches(pool_after)
    if wrong:
        print("Server configuration could not be verified after the run: " + "; ".join(wrong), file=sys.stderr)
        return 1
    if args.require_warm and warm != args.jobs:
        print("Warm-path requirement failed: not every job succeeded in warm mode.", file=sys.stderr)
        return 1
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
