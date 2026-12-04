# Performance tuning: native control and independent refill scheduling

This development release reduces control-plane work without changing the
single-use execution, container restrictions, authentication, runtime selection,
resource budgets, timeout, output limit or cleanup requirements. It does not
certify production isolation or promise a latency improvement.

## What changed

- API mode uses the already pinned local Docker API for daemon capability,
  local image availability and per-container runtime inspection. Missing
  capabilities, image inspection failures, runtime mismatches, API errors and
  uncertain cleanup still fail closed. No implicit CLI fallback.
- Multi-runtime health checks inspect the shared daemon once and each distinct
  configured image once. All three pools and the shared cleanup latch are still
  checked. No health cache obscures a newly unhealthy daemon.
- Container creation/attachment still uses the reviewed CLI path to preserve
  the existing stdin/EOF and sandbox option contract.
- Warm refill can be bounded independently from submitted job concurrency.
  In multi mode, `RYU_TORCH_REFILL_LIMIT=1` limits concurrent Torch standby
  preparation; omit it to retain the previous pool-sized default. All pending
  reservations count against the existing standby and memory ceilings.
- Each lane's stats expose `warm_refill` (limit, active, completed attempts,
  failed attempts, total preparation milliseconds, longest preparation).
  These counters reset on service restart and never include guest code or data.

## Measure before tuning

Use an equivalent pinned runtime, same host, same gVisor version, same
memory/CPU limits, same worker/pool counts and an identical workload. Compare
at concurrency 1, 2 and 4. Run each baseline/candidate pair in alternating
order; don't claim a speedup from different hosts or isolation modes.

Run `python3 scripts/benchmark_health.py --jobs 30 --concurrency 2 --output health.json`
against a healthy existing local service; this measures authenticated control
checks separately from execution. Run the existing
`python3 scripts/benchmark_multi.py --jobs 40 --concurrency 2 --output multi.json`
for mixed execution and refill stages. Repeat with the previous release and
then with `RYU_TORCH_REFILL_LIMIT=1`. Compare p50, p95, total throughput,
correctness and the refill counters. Stop on any infrastructure error,
unhealthy latch, mismatched result or leftover container.

A one-slot Torch refill limit can reduce import contention but might worsen
throughput under Torch-only load. It is an opt-in experiment, not an
unmeasured default change. Never relax the memory ceiling or reuse a used
container to improve a benchmark.

## Optional smaller NumPy image

Build the independent image on the local trusted host:

```sh
docker build -t ryu-numpy:0.1.0 runtimes/numpy
export RYU_MULTI_NUMPY_IMAGE="$(docker image inspect --format '{{.Id}}' ryu-numpy:0.1.0)"
```

Keep the Python and Torch images pinned with their existing configuration.
This lane intentionally does not contain Torch. Audit the image and run the
multi-runtime suite and numerical parity benchmark before selecting it for
a candidate. No change to the default image selection or dependency pins.

## Acceptance

- Existing unit tests and API/CLI Docker regressions pass.
- Every result remains correct across the same trusted fixture set.
- Measure a repeatable end-to-end improvement, not just fewer CLI calls.
- Validate gVisor on a dedicated non-production host before any migration.
