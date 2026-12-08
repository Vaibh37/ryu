# Ryū / Ryu

**A bounded, container-backed execution engine written in Rust.**

Ryū is an experimental, self-hosted execution service for coding platforms,
developer tooling and educational judges.

> **Development preview (0.7.2).** Authenticated loopback HTTP API,
> explicit Docker runtime selection (`runc` or optional `runsc`), and
> fail-closed admission after uncertain container cleanup. Python, NumPy
> and PyTorch keep separate single-use standby pools and shared admission.
> This is not a production security certification. See [SECURITY.md](SECURITY.md).

## Architecture

```
HTTP / CLI -> validate -> bounded admission -> worker semaphore
                                  |
                 +----------------+----------------+
                 |                                 |
           ready one-shot pool                 cold container
           (profile memory match)                  (other/miss)
                 |                                 |
                 +---------- fresh job ------------+
                                  |
                      capture + enforce deadline
                                  |
                      inspect + force-remove
                                  |
                              JSON result
```

### v0.2–0.3 performance design

- The server prestarts a bounded number of **unused, single-shot** Python
  containers. Each waits at a trusted length-prefixed bootstrap.
- A job consumes one ready container, sends code and standard input, and the
  bootstrap replaces itself with Python using exec. **A used container is
  never returned to the pool.**
- Replacements are prepared in the background while active jobs execute.
- If all standby containers are occupied, a request waits for the in-progress
  replacement (up to 30 s) instead of launching a competing cold container.
- Cold fallback is available when no standby or preparation remains, when
  the pool is disabled, or when the request uses a memory request that differs from the configured standby profile.
  A stalled preparation returns an infrastructure error, not duplicate work.
- Standby creation and attachment/start use one Docker run command. The
  container is retained until its exit state is inspected and cleanup succeeds.
- Disable the pool to compare performance or diagnose issues.
- Both paths use the same Docker restrictions and inspect/cleanup behavior.
- v0.3 uses a shared Bollard client over the active local Docker Unix socket or
  Windows named pipe for per-job exit inspection, kill, and forced removal.
  This eliminates two control subprocesses per normally completed warm job.
  Creation and interactive attachment still use Docker CLI to preserve proven
  stdin/EOF handling and the exact container restriction flags.
- The resolved daemon endpoint is pinned for both transports; remote TCP/SSH
  contexts are rejected. API errors do not silently switch transport or skip
  required cleanup. Set RYU_DOCKER_CONTROL=cli to compare or diagnose.
- Graceful shutdown drains admitted jobs, then removes every unused standby.
- The API exposes warm/cold execution mode, timing breakdown and pool status.

The configured worker count limits concurrent **submitted jobs**, including
their cleanup. In v0.3.1 the standby target can exceed the worker count:
it is a separate bound of 0–16 containers. For example, two workers with
six standby containers admit at most two active jobs and keep up to six
additional unused/preparing containers. Excess admitted jobs wait in the
bounded queue, rather than all executing against Docker simultaneously. Container preparation and removal still cost
time; the design targets latency, not a guaranteed throughput increase.

## Quickstart

Requirements: Rust stable with Cargo, Docker with a Linux daemon and working
CPU, memory, swap and PID controls. On Windows use Docker Desktop in Linux
container mode. Evaluate on a dedicated Linux VM when testing untrusted code.

```sh
docker pull python:3.11-slim
cargo fmt --all -- --check
cargo test --all-targets --locked
cargo test --locked --test docker_execution -- --ignored --test-threads=1
python scripts/local_token.py
```

In PowerShell, load the generated development credential and start the service:

```powershell
$env:RYU_API_TOKEN = Get-Content (Join-Path $env:LOCALAPPDATA "Ryu\api-token.txt") -Raw
cargo run --release -- serve
```

On Linux, use `export RYU_API_TOKEN="$(cat "$HOME/.local/share/Ryu/api-token.txt")"`
after running the token-generation script. Load the same credential in each
benchmark or HTTP-client terminal. Keep it out of Git, logs and submitted code.

The API listens at `127.0.0.1:8090`. Keep it on loopback. Press Ctrl+C on the
service terminal and wait for its graceful shutdown; do not forcibly close it.

In another terminal:

```powershell
$env:RYU_API_TOKEN = Get-Content (Join-Path $env:LOCALAPPDATA "Ryu\api-token.txt") -Raw
$headers = @{ Authorization = "Bearer $env:RYU_API_TOKEN" }
Invoke-RestMethod -Headers $headers -Uri http://127.0.0.1:8090/health
Invoke-RestMethod -Headers $headers -Uri http://127.0.0.1:8090/v1/stats
Invoke-RestMethod -Headers $headers -Method Post -Uri http://127.0.0.1:8090/v1/execute -ContentType "application/json" -InFile examples/request.json
```

CLI (cold execution; no resident pool):

```sh
cargo run --release -- run examples/hello.py
```

## API

Every listed HTTP endpoint requires `Authorization: Bearer <RYU_API_TOKEN>`.
Absent or invalid credentials return HTTP 401 before execution.

- `GET /health`: Docker and trusted image availability; does not prove
  isolation enforcement.
- `GET /v1/stats`: approximate running/queued counts, warm target,
  ready and preparing counts, whether replenishment is disabled, the pool memory profile,
  the selected Docker control transport, operator-configured image, profile name and per-job memory ceiling.
- `POST /v1/execute`: JSON code execution.

Request:

```json
{
  "code": "print(6 * 7)",
  "stdin": "",
  "timeout_ms": 3000,
  "memory_mib": 256
}
```

Result fields: id, verdict, exit_code, stdout, stderr, output_truncated,
queue_ms, elapsed_ms, execution_mode, ml_preloaded, runtime, sandbox_runtime, prepare_ms, inspect_ms, cleanup_ms, end_to_end_ms.

Verdicts: success, runtime_error, time_limit_exceeded, memory_limit_exceeded,
output_limit_exceeded. Infrastructure errors are HTTP 503, queue admission
exhaustion is 429, invalid request fields are 422 and oversized HTTP bodies are
413. Malformed JSON can return Axum's own rejection response.

### Limits and configuration

| Setting | Default | Bounds |
| --- | --- | --- |
| RYU_API_TOKEN | required for serve | 64 lowercase hexadecimal characters |
| RYU_SANDBOX_RUNTIME | runc | runc or runsc (operator only; no automatic downgrade) |
| RYU_BIND | 127.0.0.1:8090 | Loopback only |
| RYU_DOCKER_CONTROL | api | api or cli; local daemon only |
| RYU_PROFILE | python | python, numpy, ml or multi (serve only); operator only |
| RYU_ML_PRELOAD | 0 | 0 or 1; 1 requires ML profile and nonzero standby |
| RYU_IMAGE | profile default | Trusted local image or pinned image ID |
| RYU_WORKERS | 2 | 1–64 |
| RYU_QUEUE | 16 | 0–256 |
| RYU_WARM_POOL | Python min(workers, 16); ML up to 2 | 0–16, subject to ML capacity budget |
| timeout_ms | 3000 | 100–15000 |
| memory_mib | 256 (both profiles; ML callers must set explicitly) | Python 32–512, warm at 256; ML 32–2048, warm at 1024 |
| Code | — | 64 KiB maximum UTF-8 |
| stdin | — | 128 KiB maximum UTF-8 |
| HTTP request body | — | 512 KiB maximum (separate cap) |
| Captured output | — | 64 KiB raw per stream |
| Queue wait | 30 s | Fixed |
| Standby wait | 30 s | Fixed, only after worker admission |
| CPU quota | 1 core | Fixed per container |
| PIDs | 64 | Fixed per container |

Execution timeout starts before attach for cold jobs and before dispatch to an
already attached warm job. Creation, inspection, and cleanup can add latency.
`elapsed_ms` includes execution and stopping when a limit is hit.
`prepare_ms` includes pool lookup/wait or cold container creation; `cleanup_ms`
measures force-removal after inspection; `inspect_ms` measures daemon exit-state verification
(zero for jobs stopped by time/output limits); `end_to_end_ms` measures server time
from admission through cleanup. Timer fields need not sum exactly because
inspection, capture completion and scheduling also contribute.

## Dedicated runtime pools (introduced in v0.6.0)

Load the development token as described in Quickstart in both terminals before serving or benchmarking.

```
                   one global admission / worker limit
                       /              |             \
            Python route        NumPy route        Torch route
            256 MiB warm        512 MiB warm       1024 MiB warm
            no ML imports       preload NumPy      preload NumPy + Torch
                       each container is single-use
```

| Runtime | Endpoint | Warm memory | Maximum memory |
| --- | --- | ---: | ---: |
| Python | POST /v1/execute/python (also /v1/execute) | 256 MiB | 512 MiB |
| NumPy | POST /v1/execute/numpy | 512 MiB | 1024 MiB |
| PyTorch | POST /v1/execute/torch | 1024 MiB | 2048 MiB |

The trusted calling application explicitly chooses an approved runtime from
problem metadata; Ryū never guesses from source code and cannot accept an
arbitrary image selector. NumPy and Torch use the previously built CPU ML
image by default. The NumPy lane does not preload Torch, but Torch remains
installed in that shared image; selecting a lane is **not an import
allowlist or a security restriction**. Operators can provide a distinct
trusted NumPy image with RYU_MULTI_NUMPY_IMAGE. Use the Python-only base
image for ordinary standard-library code.

All lanes share one bounded admission semaphore, one worker semaphore, one
pinned Docker client and the same cleanup rules. A lane consumes a permit
through execution and cleanup; separate pools do not multiply active
concurrency. Standbys are independently bounded. Before starting, the total
configured cgroup ceilings must satisfy:

```
2048 * workers + 256 * python_pool + 512 * numpy_pool + 1024 * torch_pool <= 8192 MiB
```

This is a conservative per-process bound, not a host memory reservation or
limit on Docker overhead and leaked containers. Default two workers, two
standbys per lane = 7680 MiB of configured ceilings. Use enough Docker VM
memory and host headroom. A preload failure aborts startup and removes
other prepared pools; graceful shutdown drains the shared admitted work,
then attempts cleanup for every pool.

### Test and run locally (PowerShell)

Stop the old server with Ctrl+C; no image rebuild is required.

```powershell
$env:RYU_PROFILE = "multi"
$env:RYU_MULTI_PYTHON_IMAGE = "python:3.11-slim"
$env:RYU_MULTI_ML_IMAGE = (docker image inspect --format '{{.Id}}' ryu-ml:0.4.0)
$env:RYU_MULTI_NUMPY_IMAGE = $env:RYU_MULTI_ML_IMAGE
$env:RYU_WORKERS = "2"
$env:RYU_MULTI_PYTHON_POOL = "2"
$env:RYU_MULTI_NUMPY_POOL = "2"
$env:RYU_MULTI_TORCH_POOL = "2"
$env:RYU_DOCKER_CONTROL = "api"
cargo fmt
python scripts/test_preload.py
cargo test --all-targets
cargo test --test multi_runtime -- --ignored --test-threads=1
cargo run --release -- serve
```

The legacy RYU_IMAGE, RYU_ML_PRELOAD and RYU_WARM_POOL variables are ignored
in multi mode; use the RYU_MULTI_* variables above. /v1/stats reports shared
worker/queue counts plus individual readiness counters and configured lane
images. Each result includes the host-selected runtime and ml_preloaded.
Nonmatching memory requests are cold (explicitly marked), and the HTTP
default memory stays 256 MiB for backwards compatibility. ML requests must
explicitly pass their lane memory and a suitable timeout.

Run in a second terminal:

```powershell
python scripts/benchmark_multi.py --jobs 12 --concurrency 2 --output multi.json
```

It probes Python, NumPy-only and Torch module state, verifies all four
previous ML benchmark numerical outputs, and measures sustained latency,
pool refill delay, and throughput. The new NumPy lane uses 512 MiB and
the Torch lane uses 1024 MiB. This is a comparison of configurations,
not an isolated version-only speed claim. Keep all original judges active
until local shadow parity, concurrency and security review are complete.

## Optional ML runtime (v0.4.0)

Select **one profile per server process**. There is no client-provided image,
profile, pip-install or GPU option.

| Profile | Default image | Request ceiling | Warm memory |
| --- | --- | ---: | ---: |
| python | python:3.11-slim | 512 MiB | 256 MiB |
| ml | ryu-ml:0.4.0 | 2048 MiB | 1024 MiB |

ML checks the configured ceilings at startup:

```text
workers * 2048 MiB + standby * 1024 MiB <= 8192 MiB
```

This is a per-process configuration bound, not an overall Docker or host
memory guarantee. Two workers + two standby containers have a 6144 MiB
combined limit; 2 + 6 is rejected. Leave extra headroom for Docker and the OS.
Do not run multiple instances in order to evade this bound.

### Build and verify (PowerShell)

First stop any existing Ryū server gracefully and run the ordinary Docker
suite against the plain Python image. The optional image downloads ML wheels
during the trusted image build; it does not download packages during execution.

```powershell
$env:RYU_PROFILE = "python"
$env:RYU_IMAGE = "python:3.11-slim"
cargo fmt
cargo test --all-targets
cargo test --test docker_execution -- --ignored --test-threads=1
docker build -t ryu-ml:0.4.0 -f runtimes/ml/Dockerfile runtimes/ml
```

If the build succeeds, pin that tested local image:

```powershell
$env:RYU_PROFILE = "ml"
$env:RYU_IMAGE = (docker image inspect --format '{{.Id}}' ryu-ml:0.4.0)
$env:RYU_DOCKER_CONTROL = "api"
$env:RYU_WORKERS = "2"
$env:RYU_WARM_POOL = "2"
cargo test --test ml_execution -- --ignored --test-threads=1
cargo run --release -- serve
```

In a second terminal:

```powershell
python scripts/benchmark_ml.py --jobs 12 --concurrency 2 --require-warm
```

The benchmark verifies NumPy MSE/matrix multiplication and CPU PyTorch
autograd/attention outputs against expected values outside the sandbox. It
checks the exact installed direct package versions and reports warm mode,
latency, throughput and per-workload/stage timings. Use `--memory-mib 2048`
without `--require-warm` to evaluate a larger cold profile. For ML HTTP
requests explicitly pass `memory_mib: 1024` and `timeout_ms: 15000`;
the backward-compatible HTTP defaults are still 256 MiB and 3000 ms.

With RYU_ML_PRELOAD=0 (default), the standby process does not preload ML
libraries; imports are included in measured execution. See the experimental
v0.5 path below. The image uses CPython 3.11,
NumPy 2.4.6 and PyTorch 2.15.0 CPU wheels. See
[NumPy release notes](https://numpy.org/doc/stable/release/2.4.6-notes.html)
and [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/torch/).
Direct versions are pinned; base image tag, OS packages and transitive
dependencies are not fully hash-locked. Audit/scan the built image before use.
The same single-use containers, one CPU, 64 PIDs, 32 MiB tmpfs, read-only
root, no-network and non-root policy remain in effect. No GPU or CUDA;
JIT workloads needing writable executable files are not supported.

To switch back, stop the server, set RYU_PROFILE=python,
RYU_ML_PRELOAD=0, RYU_IMAGE=python:3.11-slim and RYU_WARM_POOL=6 before restarting.

### Experimental ML preloading (v0.5.0)

No image rebuild is needed if the tested v0.4 ML runtime is available.
With RYU_ML_PRELOAD=1 an unused standby imports NumPy and CPU PyTorch under
the existing cgroup limits before signaling a distinct readiness marker.
Then it executes one length-prefixed program in a new __main__ namespace
in that interpreter; it never loops, forks, or reuses a used container.
One job consumes one container and normal kill/inspect/remove still apply.
Only warm 1024 MiB jobs use this path; other memory requests remain cold.

This intentionally differs from a fresh execv interpreter: imported modules
and their initial state are visible to submitted code, and tracebacks can
include bootstrap frames. There is no cross-job interpreter state. This is
an experimental performance mode, not a production security upgrade.
The startup readiness deadline for a preloaded standby is 25 seconds;
startup fails if the complete configured pool cannot be prepared. A failed
refill at the matching warm profile returns an infrastructure error rather
than silently falling back. Application job timeout starts on dispatch;
queue/pool wait are still separately bounded. Import costs move into
standby preparation; throughput can get worse if every job requires a new
preloaded standby, especially under mixed NumPy/PyTorch workload.

Run the same already verified ML image and two workers/two standby:

```powershell
$env:RYU_PROFILE = "ml"
$env:RYU_IMAGE = (docker image inspect --format '{{.Id}}' ryu-ml:0.4.0)
$env:RYU_DOCKER_CONTROL = "api"
$env:RYU_WORKERS = "2"
$env:RYU_WARM_POOL = "2"
$env:RYU_ML_PRELOAD = "0"
python scripts/test_preload.py
cargo test --all-targets
cargo test --test ml_preload -- --ignored --test-threads=1
cargo run --release -- serve
```

Second terminal:

```powershell
python scripts/benchmark_ml.py --jobs 12 --concurrency 2 --require-warm --expect-preload off --idle-probes 1 --output ml-off.json
```

Stop the server with Ctrl+C, then in the server terminal:

```powershell
$env:RYU_ML_PRELOAD = "1"
cargo run --release -- serve
```

Repeat in the benchmark terminal:

```powershell
python scripts/benchmark_ml.py --jobs 12 --concurrency 2 --require-warm --expect-preload on --idle-probes 1 --output ml-on.json
```

The script verifies the actual per-job ml_preloaded flag, measures NumPy and
PyTorch import time inside a job, reports fully-ready single-request samples
separately, then reports a sustained concurrent run that includes pool
refill waits. Compare both latency and throughput using the same image,
workload, worker count, standby count, and machine. Repeat with more jobs
and alternate run order before making performance claims. Do not infer
security parity or enable production execution from this test.

## Benchmark

Reported v0.1 local baseline (30 jobs, concurrency 2, default 256 MiB; Windows
laptop with Docker Desktop and Python 3.11 slim):

| Metric | v0.1.0 | v0.2.0 (second run) | v0.2.1 | v0.3.0 |
| --- | ---: | ---: | ---: | ---: |
| Correct results | 30/30 | 30/30 | 30/30 | 30/30 |
| Jobs/s | 2.05 | 1.45 | 2.73 | 3.34 |
| p50 latency | 916.34 ms | 1355.44 ms | 657.38 ms | 600.73 ms |
| p95 latency | 1274.35 ms | 1799.85 ms | 1152.96 ms | 824.98 ms |
| Warm hit rate | N/A | 6.67% | 100% | 100% |
| Elapsed | 14.645 s | 20.71 s | 10.979 s | 8.97 s |

The first v0.2.0 run had four connection-refused errors (26/30 successful);
it is excluded from the throughput comparison. v0.2.1 fixed the scheduling
regression. These are user-reported local runs, not a controlled study.

### Sustained 100-job runs (v0.3.0, API control)

| Workers / Standby | Concurrency | Successes | p50 | p95 | Jobs/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 / 2 | 2 | 100/100 | 594.44 ms | 831.15 ms | 3.23 |
| 4 / 4 | 2 | 100/100 | 355.34 ms | 585.82 ms | 5.22 |
| 6 / 6 | 2 | 100/100 | 347.46 ms | 565.74 ms | 5.50 |
| 6 / 6 | 4 | 100/100 | 1529.73 ms | 2753.10 ms | 2.37 |

All four runs had 100% warm hit rate. The last run had severe performance
degradation across execution, preparation, inspection and cleanup, consistent
with host/daemon contention, although the precise cause is not established.
The laptop is a Ryzen 5 7235HS with 24 GB RAM and Windows Docker Desktop.
The next test keeps the six-standby pool but caps active jobs at two;
queue delay is included in the reported end-to-end latency.

Start the v0.3.1 release server with API control, two workers and six standby containers:

```powershell
$env:RYU_DOCKER_CONTROL = "api"
$env:RYU_WORKERS = "2"
$env:RYU_WARM_POOL = "6"
cargo run --release -- serve
```

In another terminal:

```powershell
python scripts/benchmark.py --jobs 100 --concurrency 4 --expect-version 0.7.2 --expect-control api --expect-workers 2 --expect-pool 6 --require-warm --output bounded-c4.json
```

For a paired same-build comparison, stop the server gracefully (Ctrl+C),
restart with `$env:RYU_DOCKER_CONTROL = "cli"`, and run the benchmark with
`--expect-control cli --output cli.json` (instead of the API equivalents). Keep worker count, pool size, image,
host settings and payload identical. Repeat both runs with 100 jobs when stable;
alternate run order to reduce thermal/load bias. The report includes separate
inspect and cleanup durations and verifies the transport before and after.
Use RYU_WARM_POOL=0 for an additional cold-path comparison (omit --require-warm
and change --expect-pool to 0).

### Reported v0.3.1 benchmark (2 workers / 6 standby, API control)

At 2-client concurrency, 100/100 small standard-library jobs succeeded:
301.19 ms p50, 595.60 ms p95, 5.83 jobs/s, 100% warm.
At 4-client concurrency, 100/100 succeeded, but p50 rose to 1658.71 ms
and throughput fell to 2.34 jobs/s. These runs were reported by the owner
on the same Windows laptop; workload and host conditions matter.

An additional public-case comparison used 12 submissions of four cases
each (MSE, dot product, softmax), concurrency 2. A local WASI
runner achieved 1987.94 ms p50 / 2496.22 ms p95 / 0.999 submissions/s.
Ryū achieved 1590.56 ms p50 / 2279.94 ms p95 / 1.149 submissions/s.
Both checked 48/48 correct cases, with 48/48 warm Ryū executions.
These were different isolation systems, not production or security parity;
no private fixtures were used.

### Reported v0.4.0 ML baseline

The owner reported 12/12 verified jobs, two workers, two standby, concurrency
2, 1024 MiB warm memory, 100% warm, pinned CPU ML runtime image. Total
elapsed 9.802 s, 1.224 jobs/s, p50 1578.50 ms, p95 2926.92 ms.

| Workload | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| NumPy MSE | 445.29 | 561.51 |
| NumPy matmul | 472.05 | 556.60 |
| Torch autograd | 2850.54 | 2926.92 |
| Torch attention | 2840.75 | 2899.64 |

These were small local workloads (three samples per workload), not a
production capacity test. Owner-reported v0.5.0 preload enabled (same two workers, two ML standbys,
12 jobs, concurrency 2, 1024 MiB): 12/12 correct, 100% warm, 0.965 jobs/s,
2172.77 ms p50, 2716.35 ms p95. NumPy MSE/matmul p50 1989.09/1831.60 ms;
Torch autograd/attention p50 2338.54/2249.33 ms. Import probe showed both
already loaded, Torch import ~0.00136 ms. Refill wait p50 1210 ms.
The mixed-workload throughput regressed against the v0.4 reported result;
the new v0.6 dedicated lane configuration is designed to reduce unnecessary
Torch initialization for NumPy/Python. Its speed is not yet measured.

A sub-300 ms median is a goal, not a measured result. Docker creation,
attachment, and removal still take time. Do not claim a speedup until measured.

## Testing

```sh
cargo test --all-targets
cargo test --test docker_execution -- --ignored --test-threads=1
cargo clippy --all-targets
```

v0.2 adds warm isolation, UTF-8 and stdin, memory-profile fallback, output and
timeout enforcement, graceful shutdown, and a pool configuration unit test.
v0.2.1 adds a saturated-pool regression: two concurrent clients and one standby,
eight successful warm executions without cold launches. Docker CI checks for
left-behind managed containers after the suite, with API and CLI modes.
v0.3 adds local-endpoint validation, daemon exit-state decoding, and a
Docker integration regression for exit code, output streams and cleanup.
v0.3.1 adds a regression for three standby containers, one active worker,
and a second queued submission; it confirms both results and pool cleanup.

## Integration

See [integration design](docs/integration.md). Ryū is a standalone execution
engine. Integrating applications retain responsibility for their own code,
private fixtures, data storage, authentication and billing. The default Python image is standard-library only; the optional CPU ML image
is a separate configuration that requires its own verification. Stronger
public-submission isolation remains future work.

## Roadmap

- 0.3: validate direct control transport, independent pool/worker bounds, and Linux performance.
- 0.4: opt-in trusted ML package image and memory profiles; validate the ML workload suite.
- 0.5: experimental single-use ML preload; compare paced and sustained latency.
- 0.6: separate runtime pools and shared global admission; verify routing and sustained performance.
- Next: stronger isolation, authenticated workers and a generic judge adapter for shadow testing.

MIT. See [LICENSE](LICENSE).


## v0.7 security validation

On the existing Windows Docker Desktop development setup, keep the multi
profile and set `RYU_SANDBOX_RUNTIME=runc`. Load the token in both terminals,
start the service, then run:

```powershell
python scripts/security_smoke.py --expect-runtime runc
python scripts/benchmark_multi.py --jobs 12 --concurrency 2
```

On a dedicated Linux test host with gVisor's `runsc` already installed and
registered with the local Docker daemon, check `docker info --format '{{json .Runtimes}}'`.
Use only reviewed, immutable local image IDs or repository digests:

```sh
export RYU_SANDBOX_RUNTIME=runsc
export RYU_PROFILE=multi
export RYU_MULTI_PYTHON_IMAGE="$(docker image inspect --format '{{.Id}}' python:3.11-slim)"
export RYU_MULTI_ML_IMAGE="$(docker image inspect --format '{{.Id}}' ryu-ml:0.4.0)"
export RYU_MULTI_NUMPY_IMAGE="$RYU_MULTI_ML_IMAGE"
export RYU_WORKERS=2
export RYU_API_TOKEN="$(cat "$HOME/.local/share/Ryu/api-token.txt")"
cargo run --release -- serve
```

In a second Linux terminal with the same token, run
`python3 scripts/security_smoke.py --expect-runtime runsc`. Startup fails if
the selected runtime is unavailable or any required standby cannot start
with that runtime. Verify runtime behavior and resource limits with the
actual host and supported packages; keep the service private. These smoke
tests are not an adversarial sandbox audit. If cleanup becomes uncertain,
inspect the dedicated daemon for orphaned containers before restarting.

## v0.7.2 HTTP ingress bounds

All authenticated execution routes on a router share eight concurrent
JSON body-read slots. A saturated reader gate returns HTTP 429 immediately.
A body read that exceeds five seconds returns HTTP 408. The existing
512 KiB body cap, decoded field limits, authorization, engine queue, and
sandbox execution deadlines are unchanged. Health/stats bypass this gate.
These bounds do not limit idle TCP connections or replace upstream quotas,
connection limits, or a dedicated production deployment.
