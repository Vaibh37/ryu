# Ryū v0.7.2 — Security Hardening Review

Date: 2026-12-03
Scope: Local development and restricted-beta preparation.

## Environment

- Windows 11 / Ubuntu 24.04 WSL2
- Docker 29.1.3
- gVisor runsc release-20261123.2
- Docker API control
- Loopback-only HTTP service
- Immutable local runtime image IDs
- Python, NumPy and PyTorch profiles
- Two shared workers, sixteen queued requests
- Six single-use standby containers
- Configured combined memory ceiling: 7680 MiB

## Changes

- Fail-closed startup when existing managed containers are detected.
- Exclusive process lock shared by serve and CLI execution.
- Graceful SIGTERM handling on Linux.
- Authenticated service-wide token bucket: burst 32, refill 16/sec.
- Health-check rate limit: burst 2, refill 2/sec.
- Maximum one concurrent health check.
- Regression coverage for Docker removal failure and all runtime lanes.
- Startup-guard and real crash-recovery regression scripts.

## Evidence

| Check | Observed result |
|---|---|
| Normal Rust tests | 31 passed across final test runs |
| Docker integration baseline | 21 passed |
| Post-hardening multi-runtime integration | Passed |
| Live Docker configuration | 132/132 checks |
| Authentication smoke | 10/10 |
| Malformed/authentication edge cases | 7/7 |
| Bounded concurrency | 18 successful, 4 rejected |
| Peak active jobs | 2 |
| Peak queued jobs | 16 |
| Authenticated rate-limit burst | 32 accepted, 32 rejected |
| Concurrent health requests | 1 accepted, 5 rejected |
| Real SIGKILL | Six orphans detected |
| Restart with orphans | Rejected |
| Orphan accumulation | Prevented in tested recovery |
| Recovery after reconciliation | Successful gVisor execution |
| Graceful shutdown | Zero remaining containers |
| Injected Docker API removal failure | All three lanes blocked |
| ML benchmark before hardening | 40/40 successful |

The complete Docker baseline was executed before these changes.
The multi-runtime integration was re-executed after hardening.
The removal failure regression uses a mock Unix-socket Docker endpoint,
not a deliberately disrupted production daemon.

## Isolation and resource evidence

Live inspection verified non-root execution, dropped capabilities,
no-new-privileges, disabled networking, read-only root filesystem,
no host mounts, bounded temporary storage and immutable images.

Host cgroups showed a one-CPU quota, a 64-task PID limit,
profile-specific memory ceilings, and zero swap allowance.

Memory exhaustion and temporary filesystem limits were observed.
Temporary filesystem execution was blocked.

The bounded guest PID test returned a runtime error; the precise guest
process boundary was not established. Guest CPU accounting was
inconclusive; host cgroup settings and throttling provide the
authoritative observed evidence.

Single-use container and ML preload regressions verified that
submitted state was not reused across jobs in the tested scenarios.
There is no application-level student identity boundary in Ryū itself.

## Performance baseline

- 40 jobs, concurrency 2
- Overall p50: 566.6 ms
- Overall p95: 7058.63 ms
- NumPy MSE p50: 153.67 ms
- NumPy matmul p50: 189.28 ms

These measurements precede the hardening changes.
PyTorch standby replenishment optimization was deliberately deferred.

## Remaining risks

- Sandbox escape vulnerabilities cannot be ruled out by these tests.
- No independent penetration test or production security certification.
- Runtime image and dependency vulnerability scans are not completed
  by this review.
- Docker, gVisor and the execution host remain trusted components.
- The process lock coordinates the same service account and state
  directory, not independent operators sharing a daemon.
- Existing in-flight work may finish after a cleanup failure.
- Service-wide rate limiting does not provide per-student quotas.
- Raw TCP connection pressure requires upstream protection.
- WSL2 validation does not establish equivalent behavior on a
  production execution host.

## Release decision

GO: Local developer use and controlled internal staging with trusted
fixtures.

NO-GO: External restricted beta with untrusted submissions until the
deployment security requirements below are completed and verified.

## Deployment gates

- Dedicated disposable Linux execution host or VM.
- No sensitive host files, production credentials or databases.
- Patched Docker and gVisor; scanned and approved immutable images.
- Private communication between the application backend and Ryū.
- No public Ryū execution endpoint.
- Service credentials stored server-side only.
- Integrating application user authentication, authorization and per-user quotas.
- Upstream connection, request and timeout limits.
- Monitoring, incident shutdown and manual orphan reconciliation.
- Repeat isolation and recovery validation on the actual host.
- Independent security assessment before unrestricted public execution.

Passing this review does not establish production-grade security.
