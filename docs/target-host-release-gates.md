# Ryū release gates — trusted staging first

This is an operator/reviewer checklist, not a deployment authorization or a
security certification. Public traffic remains blocked. The checkpoint
backend and TenseiCode hybrid integration remain opt-in/draft.

## Candidate host
Use a dedicated disposable x86-64 Linux VM, preferably Ubuntu 24.04 LTS,
with root administration, cgroup v2 CPU/memory/PID/swap enforcement,
mount namespaces, private network connectivity, and verified gVisor.
4 vCPUs, 12–16 GiB RAM and approximately 80 GiB disk is a sensible initial
combined-engine candidate (validate capacity against configured ceilings).
A smaller host may only be used for sequential trusted staging after review.
Do not colocate production application/database credentials, expose the
Docker socket, publish execution ports, or weaken a failed host check.
ARM is not production-approved solely because gVisor supports it; verify
the pinned PyTorch wheels and CPU checkpoint restore on that architecture.

Run `python3 -B scripts/check_target_host.py` under the non-root service
operator after installing the reviewed pinned runtime. This script is
read-only and refuses an ineligible environment; it is not proof of
effective per-job resource isolation.

## Immutable supply chain
- Run the release supply-chain audit. RustSec checks Cargo.lock; Trivy
  scans Python, NumPy, and CPU ML images and generates CycloneDX SBOMs.
- Block high/critical findings, unavailable scans, and unverified scanner
  artifacts. Triage every lower-severity advisory and warning.
- Record the source commit, base image digests, exact built image ID,
  transitive packages, scan date/database provenance, approved gVisor
  release checksum, and target-host kernel/Docker versions.
- Re-scan the exact immutable images actually deployed. CI-build images
  are not automatically approved for a later mutable-tag rebuild.
- Review rootfs provenance, files and ownership before checkpointing.

## Independent review handoff
A reviewer who did not implement the service must independently inspect:
- Privileged launcher, root-owned paths, Unix peer credentials, runtime
  executable provenance, snapshot immutability and entropy/RNG state.
- Attack surface, untrusted output parsing, fixed runner configuration,
  per-job cgroups, network, filesystem, capabilities and mount boundaries.
- Request limits, timeouts, cancellation, cleanup latch, restart behavior,
  cross-user isolation, resource exhaustion, and fail-closed behavior.
- TenseiCode application-level identity/quotas, private authenticated
  transport, secrets, logging, and emergency rollback.

Obtain a dated, version-specific review report with unresolved findings.
CI scans and developer testing are useful evidence, not an independent
review. Do not claim a third-party assessment without a real reviewer.

## Host validation
Repeat the pinned gVisor security workflow and checkpoint prototype
workflow against the dedicated host with only public synthetic fixtures.
Confirm startup refusal on orphans, rate/admission limits, memory
exhaustion and recovery, state/entropy separation, clean teardown,
zero leftover managed containers and bounded sustained resource use.
Repeat TenseiCode's three-lane fixture integration. Record host metrics
and p50/p95 with a matched workload; verify monitoring and rollback.
No public endpoint or real student traffic until all gates are approved.
