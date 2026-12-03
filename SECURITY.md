# Security policy

Ryū is an experimental local execution service, **not a production-grade
multi-tenant sandbox**. Do not run arbitrary internet-sourced submissions on
machines with sensitive data. Do not expose port 8090 to a network.

## Boundaries

- A Linux Docker container is created for each execution. There is no fallback
  to host execution.
- No host mounts, credentials, Docker socket or network access are passed to
  containers. Execution is non-root with dropped capabilities, read-only root
  filesystem and a limited temporary filesystem.
- The daemon must report memory, swap, CPU quota and PID limit support. Limits
  are not a guarantee against kernel or container runtime vulnerabilities.
- Use the default Docker seccomp profile, a patched Docker daemon, preferably
  rootless Docker, and a dedicated disposable execution host. Never share the
  execution host with production databases or secrets.
- The Rust service itself needs Docker daemon access. That is a privileged
  trust boundary, not a security boundary for the Rust service.
- A trusted administrator controls RYU_IMAGE. Pin an approved image digest in
  a deployment, and never allow clients to select images or Docker arguments.
- Container cleanup is attempted even on errors. Unexpected process/daemon
  death may leave containers behind. After the service stops, inspect containers
  with docker ps -a --filter label=ryu.managed=true and remove only known stale
  containers. Do not run a blanket cleanup while jobs are active.
- HTTP service authentication is required from v0.7. There is no per-user quota,
  persistent queue, hostile-load protection or completed syscall-level security audit.
  Loopback binding is deliberate.
- Output limits cap captured raw bytes per stream. JSON escaping and lossy UTF-8
  conversion may make the encoded HTTP response larger.
- Do not interpret a Python process's user-level MemoryError as definitive OOM.
  The memory-limit verdict is based on Docker's OOMKilled state.

Report suspected vulnerabilities privately to the repository maintainer. Do not
include exploit code or sensitive logs in public issues.

## Single-use standby pool (0.2)

The pool only holds containers that have never executed submitted code. The
bootstrap accepts a fixed length-prefixed code frame and replaces itself with
the Python interpreter; remaining stdin is passed unchanged. After each job,
the container is destroyed, not reset or reused. A custom memory request or
pool with no remaining preparation uses the cold path; a temporary miss waits
for the outstanding replacement. Both paths apply the same Docker restrictions.

The standby pool uses additional host resources. Since v0.3.1 its configured
bound is independent of the active worker count, with at most 16 idle/preparing
containers. Provision memory and PID capacity for both the active workers and
standby pool. Backpressure still limits active submitted jobs via the worker
semaphore, and each job retains its permit through cleanup. Failed standby
preparation falls back to cold execution; uncertain standby cleanup disables
further replenishment. Inspect the daemon if infrastructure cleanup fails.
Graceful shutdown drains active/queued work and disposes of standby containers.
Unexpected process exit or daemon failure may still leave a container behind.


## Docker control transport (0.3)

The API client uses the same pinned local daemon endpoint as Docker CLI.
Remote TCP/SSH endpoints are rejected, and the Docker socket or named pipe is
never passed into a job container. API control errors fail the request rather
than guessing exit status or silently switching transport. Force-removal remains
mandatory before returning an execution result. The local privileged control
client is not an isolation boundary; the Docker restrictions and the warnings
above still apply. The CLI attachment and creation paths are unchanged apart
from endpoint pinning.


## Opt-in ML profile (0.4)

The operator chooses a single trusted image/profile at startup. Client JSON
cannot select an image or inject Docker arguments. The ML profile raises the
per-request limit to 2048 MiB and uses 1024 MiB standby containers. The sum
of worker ceilings and standby ceilings is bounded to 8192 MiB per process.
This is not a global host resource or reservation guarantee, and unexpected
daemon/process failures can leave containers behind. Keep enough headroom
for the host and avoid running concurrent independent servers on a single
untrusted execution host.

The ML image adds native libraries and increases the code surface. It does
not make Docker a stronger security boundary. No GPU passthrough, runtime
package downloads, host mounts or network access; the existing CPU, PID,
filesystem, timeout and output constraints apply. Direct package versions
are pinned at build time, but transitive dependencies, OS packages and the
base tag are not hash-locked. Scan the resulting image and use its approved
immutable image ID/digest. Do not claim production judge isolation or ML
performance without testing.


## Experimental ML preload (0.5)

With RYU_ML_PRELOAD=1 only, trusted NumPy/PyTorch imports complete before
a dedicated ready marker. The same Python process then executes one submitted
program in a new main module; it does not execv or execute a second program.
This exposes trusted imported library state to that job and is not equivalent
to an untouched Python interpreter. No prior submitted program or secret is
preloaded. Do not use the bootstrap as a trust boundary: container restrictions,
host admission/timeout/output limits and mandatory removal are authoritative.
No change to Docker memory, CPU, PIDs, user, file or network policy is made.

Import logs are discarded before readiness so they do not become job output.
A failed initial pool preparation prevents startup; failed matching-profile
preload dispatch is an infrastructure failure. Larger/smaller memory requests
still use cold execution. The response ml_preloaded flag is generated by Rust
and indicates the dispatch path, not a claim of correct results or sandbox
strength. Treat user stdout/stderr as untrusted.


## Multi-runtime mode (0.6)

One configured process has three operator-approved image/profile mappings.
A request may choose one of three fixed runtime endpoints, not an image,
Docker options, arbitrary memory ceiling, or preloading behavior. The caller
should select the lane from trusted problem metadata, not from untrusted code.
The NumPy lane imports only NumPy during preload, but the default shared CPU
ML image also contains Torch, so the lane is not a package-availability boundary.

All three lanes share admission and active-worker semaphores; a conservative
combined active/standby cgroup ceiling of 8192 MiB is checked before Docker
starts. A request holds its worker permit through cleanup even when its HTTP
connection drops. Standbys still have one job and are destroyed, never reset.
Start/stop cleanup covers all pools. No Docker restrictions are weakened.
Different lane memory limits and extra standby containers still require
dedicated-host capacity planning and independent security review. The
combined ceiling does not guarantee absence of leaked containers or cap
daemon/host overhead. Never expose the local experimental service to
internet-sourced submissions.

## Authenticated and explicit sandbox runtime (0.7)

- HTTP health, stats and execution endpoints require the same randomly generated
  256-bit service credential. Missing, malformed, duplicate and incorrect
  Authorization headers are rejected. The secret is not returned to clients or
  provided to Docker subprocesses/guest code. Do not commit the token, send it
  to a remote server, or use the development credential for a deployment.
  This is service authentication, not student authentication or per-user quotas.
- Local development defaults to explicit `runc`. Operator-only
  `RYU_SANDBOX_RUNTIME=runsc` requires the registered gVisor runtime, immutable
  approved image references and successful standby initialization. Both warm
  and cold container paths select the configured runtime and check Docker's
  reported runtime before executing submitted code; no downgrade is allowed.
  The daemon and its runtime registration are trusted. A runtime name is not
  proof of correct installation or complete isolation.
- Removal failure sets a process-wide cleanup-uncertain latch shared by all
  lanes. New execution and further standby replenishment stop, and authenticated
  health checks report unavailable. Already-started requests may finish their
  cleanup. Stop the server, investigate the daemon and reconcile known orphaned
  containers before restarting. The latch is in memory, not durable across crashes.
- Real Linux `runsc` validation, image review, resource/isolation testing,
  deployment-level identity and network controls, and an independent security
  assessment remain necessary before handling hostile public submissions.
  Do not expose this experimental service or substitute it for the current
  production judge merely because the smoke test passes.

## Security hardening (2026-12-03)

Startup rejects existing Ryū-managed containers. An exclusive
same-account process lock prevents concurrent executable instances.
Linux SIGTERM triggers graceful shutdown.

Authenticated requests share a burst capacity of 32 and refill rate
of 16 requests per second. Health checks have additional rate and
concurrency limits.

See [the security review](docs/security-hardening-2026-12-03.md)
for evidence, remaining risks and deployment requirements.
