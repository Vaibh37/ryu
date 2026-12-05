# Experimental Ryū checkpoint API (Linux, CPU Torch)

This branch adds an opt-in backend; ordinary Docker execution is unchanged.
**Not a production deployment or a WASI benchmark.** A successful CI run
does not certify the privileged launcher for untrusted public traffic.

## Host prerequisites and trust boundary

- A dedicated Linux host with cgroup v2 memory, swap, CPU and PID controllers,
  mount namespaces, and gVisor release `20261123.2` downloaded from its official
  release and checksum-verified. Do not run in an ordinary application
  container or weaken the cgroup checks to make it start.
- A trusted, immutable CPU-only image built from `runtimes/ml`; record its
  SHA-256 image ID, export the root filesystem as root, do not expose host
  mounts, credentials or networking. The operator is responsible for the
  image provenance; an image ID argument alone is not proof of provenance.
- Provision a fresh root-owned state directory under `/var/lib` (0711),
  `private/` (0700), `private/rootfs/` and the verified gVisor executable
  `runsc` and the release sibling `gvisor-bin/` directory (both under state,
  outside private/; executable/traversable for dropped-privilege processes),
  and trusted script `private/launcher.py`. All ancestor
  directories must be root-owned and not group/world writable or symlinks.
- Run the broker independently as root in a private mount namespace, with
  an explicitly authorized **non-root** service UID/GID. The API runs as
  that user, not as root. Keep services on the same dedicated host and
  protect the Unix socket. A root peer credential is checked by Rust.
- All restored jobs must pass the host resource checks before user code
  is delivered. The broker refuses unsupported hosts and latches
  infrastructure/cleanup failures; do not use an automatic insecure fallback.

## CI reference

The workflow `.github/workflows/checkpoint-prototype.yml` contains the
tested provisioning and teardown procedure. It uses a fresh rootfs and
mount namespace, installs the verified executable under private state,
starts the launcher, and runs authenticated Rust HTTP integration tests.

The experimental API is started with `ryu serve-checkpoint` (Linux only).
Set `RYU_BIND=127.0.0.1:8080`, `RYU_CHECKPOINT_SOCKET` to the trusted socket,
`RYU_WORKERS=2`, `RYU_QUEUE=16`, and a unique `RYU_API_TOKEN` delivered as a
secret to the unprivileged API. Match broker and API worker counts (1–4).
Only CPU Torch requests with `memory_mib=1024` are supported. The API shares
the ordinary service's authenticated rate and health-concurrency limits and
same-account process lock. Run different engines under separate dedicated
service identities and isolated runtime state; do not share a Docker daemon
across independent operators. The checkpoint API remains opt-in. Do not publish
this endpoint on the public internet. Existing `ryu serve` remains unchanged.

Before any production cutover: verify runtime/image supply-chain assurance,
resource exhaustion and failure recovery on the target host, independent
security review, host fleet capacity and operational monitoring; run
same-host matched benchmarks versus the actual WASI workloads. Do not
route production TenseiCode traffic here until those gates pass.


The extended disposable CI validation now includes shared admission pressure,
160 unique authenticated concurrent fixture executions, a bounded guest memory
exhaustion case, and verified recovery. CI results apply only to the runner
configuration; these checks must be repeated on the intended dedicated host.
