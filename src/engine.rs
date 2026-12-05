use crate::model::{
    EngineError, ExecuteRequest, ExecutionMode, ExecutionResult, RuntimeProfile, Verdict,
    MAX_OUTPUT_BYTES, ML_MEMORY_BUDGET_MIB,
};
use bollard::{
    query_parameters::{KillContainerOptionsBuilder, RemoveContainerOptionsBuilder},
    Docker, API_DEFAULT_VERSION,
};
use std::{
    env,
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    sync::{mpsc, oneshot, Mutex, Notify, OnceCell, Semaphore},
    task::JoinHandle,
    time::{timeout, Instant},
};
use uuid::Uuid;

const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);
const QUEUE_TIMEOUT: Duration = Duration::from_secs(30);
const POOL_WAIT_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_WARM_STANDBY: usize = 16;
const READY: &[u8] = b"RYU_READY_V2\n";
const ML_READY: &[u8] = b"RYU_READY_ML_V1\n";
const ML_BOOTSTRAP: &str = include_str!("../runtimes/ml/preload.py");
const NUMPY_READY: &[u8] = b"RYU_READY_NUMPY_V1\n";
const NUMPY_BOOTSTRAP: &str = concat!(
    "RYU_PRELOAD_TORCH = False\n",
    include_str!("../runtimes/ml/preload.py")
);
const ML_READY_TIMEOUT: Duration = Duration::from_secs(25);

// A fresh, trusted bootstrap reads ONLY a four-byte code length and code bytes.
// os.read never buffers any of the subsequent stdin. exec replaces the bootstrap
// with an ordinary Python interpreter; user code cannot access another job.
const BOOTSTRAP: &str = r#"
import os, sys, struct

def exact(n):
    parts = bytearray()
    while len(parts) < n:
        chunk = os.read(0, n - len(parts))
        if not chunk:
            raise EOFError("incomplete execution frame")
        parts.extend(chunk)
    return bytes(parts)

os.write(1, b"RYU_READY_V2\n")
length = struct.unpack("!I", exact(4))[0]
if not 1 <= length <= 65536:
    raise ValueError("invalid execution frame")
code = exact(length).decode("utf-8")
os.execv(sys.executable, [sys.executable, "-I", "-B", "-u", "-c", code])
"#;

#[derive(Debug, Clone)]
pub struct Engine {
    image: Arc<str>,
    profile: RuntimeProfile,
    ml_preload: bool,
    slots: Arc<Semaphore>,
    admission: Arc<Semaphore>,
    workers: usize,
    capacity: u32,
    pool: Option<Arc<WarmPool>>,
    refill_limit: Option<usize>,
    runtime: Arc<OnceCell<Arc<DockerRuntime>>>,
}

impl Engine {
    pub fn new(image: String, workers: usize, queue: usize) -> Result<Self, EngineError> {
        Self::new_for_profile(image, workers, queue, RuntimeProfile::Python)
    }

    pub fn new_for_profile(
        image: String,
        workers: usize,
        queue: usize,
        profile: RuntimeProfile,
    ) -> Result<Self, EngineError> {
        profile.validate_capacity(workers, 0)?;
        if queue > 256 {
            return Err(EngineError::Invalid("workers must be 1–64 and queue 0–256"));
        }
        if image.is_empty() || image.starts_with('-') || image.chars().any(char::is_whitespace) {
            return Err(EngineError::Invalid("invalid execution image"));
        }
        Ok(Self {
            image: Arc::from(image),
            profile,
            ml_preload: false,
            slots: Arc::new(Semaphore::new(workers)),
            admission: Arc::new(Semaphore::new(workers + queue)),
            workers,
            capacity: (workers + queue) as u32,
            pool: None,
            refill_limit: None,
            runtime: Arc::new(OnceCell::new()),
        })
    }

    pub fn profile(&self) -> RuntimeProfile {
        self.profile
    }

    /// Opt-in only: preload trusted ML libraries in unused, single-use standbys.
    /// Must be set before configuring a pool; never enables cross-job reuse.
    pub fn with_ml_preload(mut self, enabled: bool) -> Result<Self, EngineError> {
        if self.pool.is_some() || (enabled && self.profile == RuntimeProfile::Python) {
            return Err(EngineError::Invalid(
                "ML preload requires a NumPy or ML profile and must be set before the pool",
            ));
        }
        self.ml_preload = enabled;
        Ok(self)
    }

    pub fn ml_preload(&self) -> bool {
        self.ml_preload
    }

    /// Limit concurrent standby initialization, independently of job admission.
    /// The default preserves the existing pool-sized refill concurrency.
    pub fn with_refill_limit(mut self, limit: usize) -> Result<Self, EngineError> {
        if self.pool.is_some() || !(1..=MAX_WARM_STANDBY).contains(&limit) {
            return Err(EngineError::Invalid(
                "refill limit must be 1–16 and configured before the warm pool",
            ));
        }
        self.refill_limit = Some(limit);
        Ok(self)
    }

    /// Prepare bounded, one-shot containers before accepting requests.
    /// Standby capacity is independent from active job concurrency.
    /// The pool is optional; cold execution remains the safe fallback.
    pub async fn with_warm_pool(mut self, size: usize) -> Result<Self, EngineError> {
        if size > MAX_WARM_STANDBY {
            return Err(EngineError::Invalid("warm pool must be 0–16"));
        }
        self.profile.validate_capacity(self.workers, size)?;
        if self.pool.is_some() {
            return Err(EngineError::Invalid("warm pool already configured"));
        }
        if size == 0 {
            if self.ml_preload {
                return Err(EngineError::Invalid(
                    "ML preload requires a nonzero warm pool",
                ));
            }
            return Ok(self);
        }
        let refill_limit = self.refill_limit.unwrap_or(size).min(size);
        let pool = Arc::new(WarmPool {
            runtime: self.runtime().await?.clone(),
            image: self.image.clone(),
            memory_mib: self.profile.warm_memory_mib(),
            profile: self.profile,
            ml_preload: self.ml_preload,
            target: size,
            refill_limit,
            prepare_slots: Semaphore::new(refill_limit),
            state: Mutex::new(PoolState::default()),
            changed: Notify::new(),
        });
        pool.replenish().await;
        pool.wait_idle().await;
        let (ready, closed) = {
            let state = pool.state.lock().await;
            (state.ready.len(), state.closed)
        };
        // Never advertise readiness after uncertain cleanup. Strict runtime
        // startup and ML preload also require all requested standbys.
        if pool.runtime.require_clean().is_err()
            || ((self.ml_preload || pool.runtime.sandbox == SandboxRuntime::Runsc)
                && (ready != size || closed))
        {
            pool.shutdown().await?;
            tracing::error!(
                ready,
                target = size,
                "required sandbox or preload initialization failed"
            );
            return Err(EngineError::Infrastructure);
        }
        tracing::info!(
            ready,
            target = size,
            ml_preload = self.ml_preload,
            "one-shot pool initialized"
        );
        self.pool = Some(pool);
        Ok(self)
    }

    /// Drain already admitted work, then remove every unused warm container.
    /// Call only after the listener stops accepting requests.
    pub async fn shutdown(&self) -> Result<(), EngineError> {
        let _drained = self
            .admission
            .clone()
            .acquire_many_owned(self.capacity)
            .await
            .map_err(|_| EngineError::Infrastructure)?;
        self.admission.close();
        self.shutdown_pool().await
    }

    async fn shutdown_pool(&self) -> Result<(), EngineError> {
        if let Some(pool) = &self.pool {
            pool.shutdown().await?;
        }
        Ok(())
    }

    /// Approximate live counters; concurrent requests can change these between reads.
    pub async fn stats(&self) -> serde_json::Value {
        let (target, ready, preparing, disabled, refill) = if let Some(pool) = &self.pool {
            let state = pool.state.lock().await;
            (
                pool.target,
                state.ready.len(),
                state.pending,
                state.closed,
                serde_json::json!({
                    "limit": pool.refill_limit,
                    "active": pool.refill_limit.saturating_sub(pool.prepare_slots.available_permits()),
                    "completed": state.prepare_completed,
                    "failed": state.prepare_failed,
                    "total_ms": state.prepare_total_ms,
                    "max_ms": state.prepare_max_ms,
                }),
            )
        } else {
            (0, 0, 0, true, serde_json::Value::Null)
        };
        let running = self.workers.saturating_sub(self.slots.available_permits());
        let admitted = (self.capacity as usize).saturating_sub(self.admission.available_permits());
        serde_json::json!({
            "docker_control": self.runtime.get().map(|runtime| runtime.mode()).unwrap_or("uninitialized"),
            "sandbox_runtime": self.runtime.get().map(|runtime| runtime.sandbox.name()).unwrap_or("uninitialized"),
            "cleanup_uncertain": self.runtime.get().is_some_and(|runtime| runtime.cleanup_uncertain.load(Ordering::SeqCst)),
            "workers": self.workers,
            "running": running,
            "queued": admitted.saturating_sub(running),
            "warm_target": target,
            "warm_ready": ready,
            "warm_preparing": preparing,
            "warm_disabled": disabled,
            "warm_refill": refill,
            "warm_memory_mib": self.profile.warm_memory_mib(),
            "max_memory_mib": self.profile.max_memory_mib(),
            "runtime_profile": self.profile.as_str(),
            "runtime_image": self.image.as_ref(),
            "ml_preload": self.ml_preload,
        })
    }

    async fn runtime(&self) -> Result<&Arc<DockerRuntime>, EngineError> {
        self.runtime
            .get_or_try_init(|| async {
                let runtime = DockerRuntime::connect().await?;
                runtime.check(&self.image).await?;
                Ok(Arc::new(runtime))
            })
            .await
    }

    pub async fn check_runtime(&self) -> Result<(), EngineError> {
        if let Some(runtime) = self.runtime.get() {
            runtime.check(&self.image).await
        } else {
            self.runtime().await.map(|_| ())
        }
    }

    pub async fn require_empty_managed_daemon(&self) -> Result<(), EngineError> {
        let runtime = self.runtime().await?;
        runtime.require_clean()?;
        let containers = control(runtime.command().args([
            "ps", "--all", "--quiet", "--filter", "label=ryu.managed=true",
        ])).await?;

        if !containers.trim().is_empty() {
            tracing::error!(
                count = containers.lines().count(),
                "startup blocked: existing Ryū-managed containers"
            );
            return Err(EngineError::Infrastructure);
        }
        Ok(())
    }

    pub async fn execute(&self, request: ExecuteRequest) -> Result<ExecutionResult, EngineError> {
        request.validate_for(self.profile)?;
        if let Some(runtime) = self.runtime.get() {
            runtime.require_clean()?;
        }
        if self.ml_preload && self.pool.is_none() {
            return Err(EngineError::Invalid(
                "ML preload requires a configured warm pool",
            ));
        }
        let admitted = self
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| EngineError::Busy)?;
        let enqueued = Instant::now();
        let engine = self.clone();

        // The job owns its permits and cleanup. Dropping the HTTP request does
        // not abort execution or release its worker slot early.
        tokio::spawn(async move {
            let _admitted = admitted;
            let _slot = timeout(QUEUE_TIMEOUT, engine.slots.clone().acquire_owned())
                .await
                .map_err(|_| EngineError::QueueTimeout)?
                .map_err(|_| EngineError::Infrastructure)?;
            let queue_ms = millis(enqueued.elapsed());
            let mut result = engine.run(request, queue_ms).await?;
            result.end_to_end_ms = millis(enqueued.elapsed());
            result.runtime = engine.profile.as_str().to_owned();
            Ok(result)
        })
        .await
        .map_err(|_| EngineError::Infrastructure)?
    }

    async fn run(
        &self,
        request: ExecuteRequest,
        queue_ms: u64,
    ) -> Result<ExecutionResult, EngineError> {
        let runtime = self.runtime().await?;
        runtime.require_clean()?;
        let prepared_at = Instant::now();
        if request.memory_mib == self.profile.warm_memory_mib() {
            if let Some(pool) = &self.pool {
                if let Some(prepared) = pool.take().await? {
                    if runtime.require_clean().is_err() {
                        let _ = dispose(runtime, prepared).await;
                        return Err(EngineError::Infrastructure);
                    }
                    let Prepared { id, name, child } = prepared;
                    let prepare_ms = millis(prepared_at.elapsed());
                    let result = run_attached(
                        runtime,
                        &id,
                        &name,
                        child,
                        request,
                        queue_ms,
                        ExecutionMode::Warm,
                        Instant::now(),
                        prepare_ms,
                    )
                    .await
                    .map(|mut result| {
                        result.ml_preloaded = pool.ml_preload;
                        result
                    });
                    return cleanup_result(runtime, &name, result).await;
                }
                // Do not quietly replace an unavailable preloaded standby
                // with a different execution mode at the same memory profile.
                if self.ml_preload {
                    return Err(EngineError::Infrastructure);
                }
            }
        }
        runtime.require_clean()?;
        let id = Uuid::new_v4().simple().to_string();
        let name = format!("ryu-{id}");
        if let Err(error) = create_container(
            runtime,
            &self.image,
            &name,
            request.memory_mib,
            &request.code,
        )
        .await
        {
            let _ = runtime.remove(&name).await;
            return Err(error);
        }
        if runtime.require_clean().is_err() {
            let _ = runtime.remove(&name).await;
            return Err(EngineError::Infrastructure);
        }
        let prepare_ms = millis(prepared_at.elapsed());
        let started = Instant::now();
        let result = match attach(runtime, &name) {
            Ok(child) => {
                run_attached(
                    runtime,
                    &id,
                    &name,
                    child,
                    request,
                    queue_ms,
                    ExecutionMode::Cold,
                    started,
                    prepare_ms,
                )
                .await
            }
            Err(error) => Err(error),
        };
        cleanup_result(runtime, &name, result).await
    }
}

/// All lanes share the exact same admission, worker permits and pinned Docker
/// client. Only approved runtime labels select between operator-configured images.
#[derive(Clone, Debug)]
pub struct MultiEngine {
    python: Engine,
    numpy: Engine,
    torch: Engine,
    memory_ceiling_mib: usize,
}

#[derive(Clone, Debug)]
pub struct MultiConfig {
    pub python_image: String,
    pub numpy_image: String,
    pub torch_image: String,
    pub workers: usize,
    pub queue: usize,
    pub python_pool: usize,
    pub numpy_pool: usize,
    pub torch_pool: usize,
}

impl MultiConfig {
    pub fn memory_ceiling_mib(&self) -> Result<usize, EngineError> {
        if !(1..=4).contains(&self.workers)
            || self.queue > 256
            || [self.python_pool, self.numpy_pool, self.torch_pool]
                .iter()
                .any(|&n| !(1..=16).contains(&n))
        {
            return Err(EngineError::Invalid(
                "multi workers must be 1–4, queue 0–256, each pool 1–16",
            ));
        }
        // Worst-case every active slot is a maximum-size Torch request,
        // while all configured standby/preparing containers exist.
        let limit = self.workers * RuntimeProfile::Ml.max_memory_mib() as usize
            + self.python_pool * RuntimeProfile::Python.warm_memory_mib() as usize
            + self.numpy_pool * RuntimeProfile::Numpy.warm_memory_mib() as usize
            + self.torch_pool * RuntimeProfile::Ml.warm_memory_mib() as usize;
        if limit > ML_MEMORY_BUDGET_MIB {
            return Err(EngineError::Invalid(
                "combined multi-runtime memory ceiling exceeds 8192 MiB",
            ));
        }
        Ok(limit)
    }
}

impl MultiEngine {
    pub async fn start(config: MultiConfig) -> Result<Self, EngineError> {
        let limit = config.torch_pool;
        Self::start_with_torch_refill_limit(config, limit).await
    }

    pub async fn start_with_torch_refill_limit(
        config: MultiConfig,
        torch_refill_limit: usize,
    ) -> Result<Self, EngineError> {
        let memory_ceiling_mib = config.memory_ceiling_mib()?;
        let python = Engine::new_for_profile(
            config.python_image,
            config.workers,
            config.queue,
            RuntimeProfile::Python,
        )?;
        let mut numpy = Engine::new_for_profile(
            config.numpy_image,
            config.workers,
            config.queue,
            RuntimeProfile::Numpy,
        )?
        .with_ml_preload(true)?;
        let mut torch = Engine::new_for_profile(
            config.torch_image,
            config.workers,
            config.queue,
            RuntimeProfile::Ml,
        )?
        .with_ml_preload(true)?
        .with_refill_limit(torch_refill_limit)?;
        for lane in [&mut numpy, &mut torch] {
            lane.slots = python.slots.clone();
            lane.admission = python.admission.clone();
            lane.runtime = python.runtime.clone();
        }
        // Check all approved images on the same pinned local Docker endpoint
        // before creating any containers.
        for lane in [&python, &numpy, &torch] {
            lane.check_runtime().await?;
        }
        python.require_empty_managed_daemon().await?;
        let python = python.with_warm_pool(config.python_pool).await?;
        let numpy = match numpy.with_warm_pool(config.numpy_pool).await {
            Ok(lane) => lane,
            Err(error) => {
                python.shutdown_pool().await?;
                return Err(error);
            }
        };
        let torch = match torch.with_warm_pool(config.torch_pool).await {
            Ok(lane) => lane,
            Err(error) => {
                let a = python.shutdown_pool().await;
                let b = numpy.shutdown_pool().await;
                a?;
                b?;
                return Err(error);
            }
        };
        let multi = Self {
            python,
            numpy,
            torch,
            memory_ceiling_mib,
        };
        // Do not advertise multi-runtime readiness with an incomplete pool.
        for lane in [&multi.python, &multi.numpy, &multi.torch] {
            let stats = lane.stats().await;
            if stats["warm_ready"] != stats["warm_target"]
                || stats["warm_disabled"].as_bool() != Some(false)
            {
                multi.shutdown().await?;
                return Err(EngineError::Infrastructure);
            }
        }
        Ok(multi)
    }

    pub async fn execute(
        &self,
        runtime: &str,
        request: ExecuteRequest,
    ) -> Result<ExecutionResult, EngineError> {
        let lane = match runtime {
            "python" => &self.python,
            "numpy" => &self.numpy,
            "torch" => &self.torch,
            _ => {
                return Err(EngineError::Invalid(
                    "runtime must be python, numpy or torch",
                ))
            }
        };
        let mut result = lane.execute(request).await?;
        result.runtime = runtime.to_owned();
        Ok(result)
    }

    pub async fn check_runtime(&self) -> Result<(), EngineError> {
        // All lanes share the same pinned daemon. Check its capabilities once
        // and each distinct image once, not once per lane. Still check every
        // lane's pool and the shared cleanup latch on every health request.
        let runtime = self.python.runtime().await?;
        runtime
            .check_images(&[
                self.python.image.as_ref(),
                self.numpy.image.as_ref(),
                self.torch.image.as_ref(),
            ])
            .await?;
        for lane in [&self.python, &self.numpy, &self.torch] {
            if lane.stats().await["warm_disabled"].as_bool() != Some(false) {
                return Err(EngineError::Infrastructure);
            }
        }
        runtime.require_clean()
    }

    pub async fn stats(&self) -> serde_json::Value {
        let python = self.python.stats().await;
        let numpy = self.numpy.stats().await;
        let torch = self.torch.stats().await;
        serde_json::json!({
            "runtime_profile": "multi",
            "docker_control": python["docker_control"],
            "sandbox_runtime": python["sandbox_runtime"],
            "cleanup_uncertain": python["cleanup_uncertain"],
            "workers": python["workers"],
            "running": python["running"],
            "queued": python["queued"],
            "memory_ceiling_mib": self.memory_ceiling_mib,
            "pools": {"python": python, "numpy": numpy, "torch": torch}
        })
    }

    pub async fn shutdown(&self) -> Result<(), EngineError> {
        // Drain one shared admission semaphore once; then dispose every pool
        // even if one cleanup reports failure.
        let _drained = self
            .python
            .admission
            .clone()
            .acquire_many_owned(self.python.capacity)
            .await
            .map_err(|_| EngineError::Infrastructure)?;
        self.python.admission.close();
        let a = self.python.shutdown_pool().await;
        let b = self.numpy.shutdown_pool().await;
        let c = self.torch.shutdown_pool().await;
        a?;
        b?;
        c?;
        Ok(())
    }
}

async fn cleanup_result(
    runtime: &DockerRuntime,
    name: &str,
    result: Result<ExecutionResult, EngineError>,
) -> Result<ExecutionResult, EngineError> {
    let started = Instant::now();
    if runtime.remove(name).await.is_err() {
        tracing::error!(container = %name, "container cleanup failed");
        return Err(EngineError::Infrastructure);
    }
    result.map(|mut result| {
        result.cleanup_ms = millis(started.elapsed());
        result
    })
}

fn container_command(
    runtime: &DockerRuntime,
    action: &str,
    image: &str,
    name: &str,
    memory_mib: u32,
    code: &str,
) -> Command {
    let memory = format!("{memory_mib}m");
    let mut command = runtime.command();
    command.args([
        action,
        "--name",
        name,
        "--label",
        "ryu.managed=true",
        "--runtime",
        runtime.sandbox.name(),
        "--pull",
        "never",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        "64",
        "--memory",
        &memory,
        "--memory-swap",
        &memory,
        "--cpus",
        "1",
        "--user",
        "65534:65534",
        "--init",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=32m",
        "--ulimit",
        "nofile=64:64",
        "--ulimit",
        "core=0:0",
        "--log-driver",
        "none",
        "--interactive",
        "--workdir",
        "/tmp",
        "--entrypoint",
        "python",
        image,
        "-I",
        "-B",
        "-u",
        "-c",
        code,
    ]);
    command
}

async fn create_container(
    runtime: &DockerRuntime,
    image: &str,
    name: &str,
    memory_mib: u32,
    code: &str,
) -> Result<(), EngineError> {
    runtime.require_clean()?;
    control(&mut container_command(
        runtime, "create", image, name, memory_mib, code,
    ))
    .await?;
    runtime.verify_container_runtime(name).await
}

fn spawn_attached(command: &mut Command) -> Result<Child, EngineError> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| EngineError::Infrastructure)
}

fn attach(runtime: &DockerRuntime, name: &str) -> Result<Child, EngineError> {
    spawn_attached(
        runtime
            .command()
            .args(["start", "--attach", "--interactive", name]),
    )
}

#[derive(Debug)]
struct Prepared {
    id: String,
    name: String,
    child: Child,
}

#[derive(Debug, Default)]
struct PoolState {
    ready: Vec<Prepared>,
    pending: usize,
    closed: bool,
    cleanup_failed: bool,
    prepare_completed: u64,
    prepare_failed: u64,
    prepare_total_ms: u64,
    prepare_max_ms: u64,
}

#[derive(Debug)]
struct WarmPool {
    runtime: Arc<DockerRuntime>,
    image: Arc<str>,
    memory_mib: u32,
    profile: RuntimeProfile,
    ml_preload: bool,
    target: usize,
    refill_limit: usize,
    prepare_slots: Semaphore,
    state: Mutex<PoolState>,
    changed: Notify,
}

impl WarmPool {
    async fn replenish(self: &Arc<Self>) {
        let mut state = self.state.lock().await;
        self.schedule_locked(&mut state);
    }

    fn schedule_locked(self: &Arc<Self>, state: &mut PoolState) {
        if state.closed || self.runtime.require_clean().is_err() {
            return;
        }
        let needed = self
            .target
            .saturating_sub(state.ready.len() + state.pending);
        state.pending += needed;
        for _ in 0..needed {
            let pool = self.clone();
            tokio::spawn(async move {
                // Reservations waiting for a refill slot count toward the
                // original standby bound. They never open additional containers.
                let preparation = match pool.prepare_slots.acquire().await {
                    Ok(_permit) => {
                        if pool.state.lock().await.closed {
                            None
                        } else {
                            let started = Instant::now();
                            let result = prepare_warm(
                                &pool.runtime,
                                &pool.image,
                                pool.memory_mib,
                                pool.profile,
                                pool.ml_preload,
                            )
                            .await;
                            Some((result, millis(started.elapsed())))
                        }
                    }
                    Err(_) => Some((Err(WarmPrepareError::Unavailable), 0)),
                };
                let mut state = pool.state.lock().await;
                if let Some((result, duration_ms)) = preparation {
                    state.prepare_completed = state.prepare_completed.saturating_add(1);
                    state.prepare_total_ms = state.prepare_total_ms.saturating_add(duration_ms);
                    state.prepare_max_ms = state.prepare_max_ms.max(duration_ms);
                    if result.is_err() {
                        state.prepare_failed = state.prepare_failed.saturating_add(1);
                    }
                    match result {
                        Ok(prepared) if !state.closed => state.ready.push(prepared),
                        Ok(prepared) => {
                            drop(state);
                            let failed = dispose(&pool.runtime, prepared).await.is_err();
                            state = pool.state.lock().await;
                            state.cleanup_failed |= failed;
                        }
                        Err(WarmPrepareError::Unavailable) => {
                            tracing::warn!(ml_preload = pool.ml_preload, "warm preparation failed")
                        }
                        Err(WarmPrepareError::CleanupUncertain) => {
                            // Stop creating standby containers after uncertain cleanup.
                            state.closed = true;
                            state.cleanup_failed = true;
                            tracing::error!(
                                "warm preparation cleanup uncertain; pool replenishment disabled"
                            );
                        }
                    }
                }
                state.pending -= 1;
                drop(state);
                pool.changed.notify_waiters();
            });
        }
    }

    async fn wait_idle(&self) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.state.lock().await.pending == 0 {
                return;
            }
            changed.await;
        }
    }

    async fn take(self: &Arc<Self>) -> Result<Option<Prepared>, EngineError> {
        // Request a refill if necessary. Under sustained traffic, consume the
        // replacements instead of creating duplicate cold containers.
        self.replenish().await;
        let deadline = Instant::now() + POOL_WAIT_TIMEOUT;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            self.runtime.require_clean()?;
            let (candidate, pending) = {
                let mut state = self.state.lock().await;
                if self.ml_preload && state.closed {
                    return Err(EngineError::Infrastructure);
                }
                let candidate = state.ready.pop();
                if candidate.is_some() {
                    // Reserve a replacement before another consumer can see an
                    // empty pool with no pending work.
                    self.schedule_locked(&mut state);
                }
                (candidate, state.pending)
            };
            if let Some(mut candidate) = candidate {
                if matches!(candidate.child.try_wait(), Ok(None)) {
                    return Ok(Some(candidate));
                }
                tracing::warn!("discarding stopped warm container");
                if dispose(&self.runtime, candidate).await.is_err() {
                    let mut state = self.state.lock().await;
                    state.cleanup_failed = true;
                    state.closed = true;
                    return Err(EngineError::Infrastructure);
                }
                self.replenish().await;
                continue;
            }
            if pending == 0 {
                // Only use cold execution when no replacement is in flight.
                return Ok(None);
            }
            // A stalled daemon must not start competing cold containers.
            tokio::time::timeout_at(deadline, changed)
                .await
                .map_err(|_| EngineError::Infrastructure)?;
        }
    }

    async fn shutdown(&self) -> Result<(), EngineError> {
        let ready = {
            let mut state = self.state.lock().await;
            state.closed = true;
            std::mem::take(&mut state.ready)
        };
        for prepared in ready {
            if dispose(&self.runtime, prepared).await.is_err() {
                self.state.lock().await.cleanup_failed = true;
            }
        }
        self.wait_idle().await;
        if self.state.lock().await.cleanup_failed {
            Err(EngineError::Infrastructure)
        } else {
            Ok(())
        }
    }
}

enum WarmPrepareError {
    Unavailable,
    CleanupUncertain,
}

async fn prepare_warm(
    runtime: &DockerRuntime,
    image: &str,
    memory_mib: u32,
    profile: RuntimeProfile,
    ml_preload: bool,
) -> Result<Prepared, WarmPrepareError> {
    if runtime.require_clean().is_err() {
        return Err(WarmPrepareError::Unavailable);
    }
    let (bootstrap, ready_marker, ready_timeout) = match (profile, ml_preload) {
        (RuntimeProfile::Numpy, true) => (NUMPY_BOOTSTRAP, NUMPY_READY, ML_READY_TIMEOUT),
        (RuntimeProfile::Ml, true) => (ML_BOOTSTRAP, ML_READY, ML_READY_TIMEOUT),
        _ => (BOOTSTRAP, READY, CONTROL_TIMEOUT),
    };
    let id = Uuid::new_v4().simple().to_string();
    let name = format!("ryu-{id}");
    // Run combines creation and attachment/start in one CLI invocation.
    // No --rm: retain daemon exit state until verified cleanup.
    let mut child = match spawn_attached(&mut container_command(
        runtime, "run", image, &name, memory_mib, bootstrap,
    )) {
        Ok(child) => child,
        Err(_) => return Err(WarmPrepareError::Unavailable),
    };
    let result: Result<Prepared, EngineError> = async {
        let mut actual = vec![0u8; ready_marker.len()];
        let stdout = child.stdout.as_mut().ok_or(EngineError::Infrastructure)?;
        timeout(ready_timeout, stdout.read_exact(&mut actual))
            .await
            .map_err(|_| EngineError::Infrastructure)?
            .map_err(|_| EngineError::Infrastructure)?;
        if actual.as_slice() != ready_marker {
            return Err(EngineError::Infrastructure);
        }
        runtime.verify_container_runtime(&name).await?;
        runtime.require_clean()?;
        Ok(Prepared {
            id,
            name: name.clone(),
            child,
        })
    }
    .await;
    match result {
        Ok(prepared) => Ok(prepared),
        Err(_) => {
            if runtime.remove(&name).await.is_err() {
                tracing::error!(container = %name, "failed to remove after warm readiness error");
                Err(WarmPrepareError::CleanupUncertain)
            } else {
                Err(WarmPrepareError::Unavailable)
            }
        }
    }
}

async fn dispose(runtime: &DockerRuntime, mut prepared: Prepared) -> Result<(), EngineError> {
    let removed = runtime.remove(&prepared.name).await;
    stop_child(&mut prepared.child).await;
    removed
}

async fn control(command: &mut Command) -> Result<String, EngineError> {
    command.kill_on_drop(true);
    let output = timeout(CONTROL_TIMEOUT, command.output())
        .await
        .map_err(|_| EngineError::Infrastructure)?
        .map_err(|_| EngineError::Infrastructure)?;
    if !output.status.success() {
        // Do not return internal Docker stderr or host information to clients.
        tracing::warn!(status = ?output.status.code(), "Docker control command failed");
        return Err(EngineError::Infrastructure);
    }
    String::from_utf8(output.stdout).map_err(|_| EngineError::Infrastructure)
}

// Keep the attached CLI stream (including stdin EOF behavior) but move
// finite control requests to a shared Docker client. Resolve a single local
// daemon at initialization so CLI and API cannot accidentally target different
// contexts. No TCP daemon exposure is required or supported.
#[derive(Debug)]
struct DockerRuntime {
    host: String,
    api: Option<Docker>,
    sandbox: SandboxRuntime,
    cleanup_uncertain: AtomicBool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SandboxRuntime {
    Runc,
    Runsc,
}

impl SandboxRuntime {
    fn parse(value: &str) -> Result<Self, EngineError> {
        match value {
            "runc" => Ok(Self::Runc),
            "runsc" => Ok(Self::Runsc),
            _ => Err(EngineError::Invalid(
                "RYU_SANDBOX_RUNTIME must be runc or runsc",
            )),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Runc => "runc",
            Self::Runsc => "runsc",
        }
    }
    fn registered(self, info: &serde_json::Value) -> bool {
        info.get("Runtimes")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|runtimes| runtimes.contains_key(self.name()))
    }
}

fn pinned_image(image: &str) -> bool {
    let digest = if let Some(digest) = image.strip_prefix("sha256:") {
        digest
    } else if let Some((repository, digest)) = image.rsplit_once("@sha256:") {
        if repository.is_empty() {
            return false;
        }
        digest
    } else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_local_endpoint(host: &str) -> bool {
    if cfg!(windows) {
        let Some(pipe) = host.strip_prefix("npipe:////./pipe/") else {
            return false;
        };
        !pipe.is_empty()
            && pipe
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
    } else {
        host.strip_prefix("unix://").is_some_and(|path| {
            path.starts_with('/') && !path.starts_with("//") && !path.contains('\0')
        })
    }
}

impl DockerRuntime {
    async fn connect() -> Result<Self, EngineError> {
        let sandbox = match env::var("RYU_SANDBOX_RUNTIME") {
            Ok(value) => SandboxRuntime::parse(&value)?,
            Err(env::VarError::NotPresent) => SandboxRuntime::Runc,
            Err(_) => return Err(EngineError::Invalid("invalid RYU_SANDBOX_RUNTIME")),
        };
        let transport = env::var("RYU_DOCKER_CONTROL").unwrap_or_else(|_| "api".into());
        if transport != "api" && transport != "cli" {
            return Err(EngineError::Invalid(
                "RYU_DOCKER_CONTROL must be api or cli",
            ));
        }
        // Docker's documented precedence: DOCKER_CONTEXT overrides DOCKER_HOST.
        let context_set = env::var("DOCKER_CONTEXT").is_ok_and(|v| !v.is_empty());
        let explicit_host = env::var("DOCKER_HOST").ok().filter(|v| !v.is_empty());
        let host = match (context_set, explicit_host) {
            (false, Some(host)) => host,
            _ => control(Command::new("docker").env_remove("RYU_API_TOKEN").args([
                "context",
                "inspect",
                "--format",
                "{{.Endpoints.docker.Host}}",
            ]))
            .await?
            .trim()
            .to_owned(),
        };
        if !is_local_endpoint(&host) {
            tracing::error!("Ryu requires a local Docker Unix socket or Windows named pipe");
            return Err(EngineError::Infrastructure);
        }
        let api = if transport == "api" {
            let client =
                Docker::connect_with_local(&host, CONTROL_TIMEOUT.as_secs(), API_DEFAULT_VERSION)
                    .map_err(|_| EngineError::Infrastructure)?;
            Some(
                timeout(CONTROL_TIMEOUT, client.negotiate_version())
                    .await
                    .map_err(|_| EngineError::Infrastructure)?
                    .map_err(|_| EngineError::Infrastructure)?,
            )
        } else {
            None
        };
        tracing::info!(docker_control = %transport, sandbox_runtime = sandbox.name(), "Docker control transport initialized");
        Ok(Self {
            host,
            api,
            sandbox,
            cleanup_uncertain: AtomicBool::new(false),
        })
    }

    fn mode(&self) -> &'static str {
        if self.api.is_some() {
            "api"
        } else {
            "cli"
        }
    }

    fn command(&self) -> Command {
        let mut command = Command::new("docker");
        command
            .env_remove("RYU_API_TOKEN")
            .env_remove("DOCKER_CONTEXT")
            .env_remove("DOCKER_HOST")
            .env_remove("DOCKER_TLS_VERIFY")
            .env_remove("DOCKER_TLS")
            .env_remove("DOCKER_CERT_PATH")
            .env_remove("DOCKER_API_VERSION")
            .arg("--host")
            .arg(&self.host);
        command
    }

    fn require_clean(&self) -> Result<(), EngineError> {
        if self.cleanup_uncertain.load(Ordering::SeqCst) {
            Err(EngineError::Infrastructure)
        } else {
            Ok(())
        }
    }

    async fn verify_container_runtime(&self, name: &str) -> Result<(), EngineError> {
        // Query the trusted daemon, not the guest. Never infer the runtime from
        // the launch request or downgrade to a different control transport.
        let actual = if let Some(api) = &self.api {
            let info = api_call(api.inspect_container(name, None)).await?;
            info.host_config.and_then(|config| config.runtime)
        } else {
            let value = control(
                self.command()
                    .args(["inspect", "--format", "{{.HostConfig.Runtime}}", name]),
            )
            .await?;
            Some(value.trim().to_owned())
        };
        if actual.as_deref() != Some(self.sandbox.name()) {
            tracing::error!(
                requested = self.sandbox.name(),
                "container runtime mismatch"
            );
            return Err(EngineError::Infrastructure);
        }
        Ok(())
    }

    async fn check(&self, image: &str) -> Result<(), EngineError> {
        self.check_images(&[image]).await
    }

    async fn check_images(&self, images: &[&str]) -> Result<(), EngineError> {
        self.require_clean()?;
        if self.sandbox == SandboxRuntime::Runsc && images.iter().any(|image| !pinned_image(image)) {
            return Err(EngineError::Invalid(
                "runsc requires immutable local image IDs or repository digests",
            ));
        }
        // API mode uses the same pinned daemon and timeout, without launching
        // a subprocess. CLI mode remains a separate explicit diagnostic path.
        let info = if let Some(api) = &self.api {
            let info = api_call(api.info()).await?;
            serde_json::to_value(info).map_err(|_| EngineError::Infrastructure)?
        } else {
            let capabilities =
                control(self.command().args(["info", "--format", "{{json .}}"])).await?;
            serde_json::from_str(&capabilities).map_err(|_| EngineError::Infrastructure)?
        };
        validate_daemon_info(&info, self.sandbox)?;
        for (index, image) in images.iter().enumerate() {
            if images[..index].contains(image) {
                continue;
            }
            if let Some(api) = &self.api {
                api_call(api.inspect_image(image)).await?;
            } else {
                control(self.command().args(["image", "inspect", *image])).await?;
            }
        }
        if let Some(api) = &self.api {
            api_call(api.ping()).await?;
        }
        self.require_clean()
    }

    async fn inspect_exit(&self, name: &str) -> Result<(i32, bool), EngineError> {
        if let Some(api) = &self.api {
            let info = api_call(api.inspect_container(name, None)).await?;
            let state =
                serde_json::to_value(info.state).map_err(|_| EngineError::Infrastructure)?;
            return parse_exit_state(&state);
        }
        let state = control(
            self.command()
                .args(["inspect", "--format", "{{json .State}}", name]),
        )
        .await?;
        parse_exit_state(&serde_json::from_str(&state).map_err(|_| EngineError::Infrastructure)?)
    }

    async fn kill(&self, name: &str) -> Result<(), EngineError> {
        if let Some(api) = &self.api {
            let options = KillContainerOptionsBuilder::default()
                .signal("SIGKILL")
                .build();
            api_call(api.kill_container(name, Some(options))).await
        } else {
            control(self.command().args(["kill", name]))
                .await
                .map(|_| ())
        }
    }

    async fn remove(&self, name: &str) -> Result<(), EngineError> {
        let result = if let Some(api) = &self.api {
            let options = RemoveContainerOptionsBuilder::default().force(true).build();
            api_call(api.remove_container(name, Some(options))).await
        } else {
            control(self.command().args(["rm", "--force", name]))
                .await
                .map(|_| ())
        };
        if result.is_err() {
            // Conservative global latch shared by all runtime lanes. Even an
            // ambiguous remove failure must stop admissions until an operator
            // inspects the daemon and restarts. Still allow cleanup attempts.
            self.cleanup_uncertain.store(true, Ordering::SeqCst);
            tracing::error!("container removal uncertain; new execution stopped");
        }
        result
    }
}

// Shared validation keeps API/CLI behavior identical and rejects absent fields.
fn validate_daemon_info(
    info: &serde_json::Value,
    sandbox: SandboxRuntime,
) -> Result<(), EngineError> {
    let enabled = |field: &str| info.get(field).and_then(serde_json::Value::as_bool) == Some(true);
    if info.get("OSType").and_then(serde_json::Value::as_str) != Some("linux")
        || !enabled("MemoryLimit")
        || !enabled("SwapLimit")
        || !(enabled("CpuCfsQuota") || enabled("CPUCfsQuota"))
        || !enabled("PidsLimit")
    {
        tracing::error!("Linux Docker with memory, swap, CPU and PID limit support is required");
        return Err(EngineError::Infrastructure);
    }
    if !sandbox.registered(info) {
        tracing::error!(
            runtime = sandbox.name(),
            "required Docker sandbox runtime is not registered"
        );
        return Err(EngineError::Infrastructure);
    }
    Ok(())
}

async fn api_call<T>(
    future: impl std::future::Future<Output = Result<T, bollard::errors::Error>>,
) -> Result<T, EngineError> {
    match timeout(CONTROL_TIMEOUT, future).await {
        Ok(Ok(value)) => Ok(value),
        _ => {
            // Never expose daemon response bodies to the execution client.
            tracing::warn!("Docker Engine API control request failed");
            Err(EngineError::Infrastructure)
        }
    }
}

fn parse_exit_state(state: &serde_json::Value) -> Result<(i32, bool), EngineError> {
    if state.get("Status").and_then(serde_json::Value::as_str) != Some("exited") {
        return Err(EngineError::Infrastructure);
    }
    let code = state
        .get("ExitCode")
        .and_then(serde_json::Value::as_i64)
        .and_then(|code| i32::try_from(code).ok())
        .ok_or(EngineError::Infrastructure)?;
    let oom = state
        .get("OOMKilled")
        .and_then(serde_json::Value::as_bool)
        .ok_or(EngineError::Infrastructure)?;
    Ok((code, oom))
}

fn millis(duration: Duration) -> u64 {
    duration.as_millis().min(u64::MAX as u128) as u64
}

struct Capture {
    bytes: Vec<u8>,
    truncated: bool,
}

async fn capture<R: AsyncRead + Unpin>(
    mut reader: R,
    overflow: mpsc::Sender<()>,
) -> std::io::Result<Capture> {
    let mut bytes = Vec::new();
    let mut truncated = false;
    let mut buffer = [0u8; 8192];

    loop {
        let n = reader.read(&mut buffer).await?;
        if n == 0 {
            break;
        }
        let remaining = MAX_OUTPUT_BYTES.saturating_sub(bytes.len());
        let retained = remaining.min(n);
        bytes.extend_from_slice(&buffer[..retained]);
        if retained < n && !truncated {
            truncated = true;
            let _ = overflow.try_send(());
        }
        // Continue draining until the container stops without growing memory.
    }
    Ok(Capture { bytes, truncated })
}

async fn finish_capture(
    handle: &mut JoinHandle<std::io::Result<Capture>>,
) -> Result<Capture, EngineError> {
    match timeout(CONTROL_TIMEOUT, &mut *handle).await {
        Ok(Ok(Ok(capture))) => Ok(capture),
        _ => {
            handle.abort();
            Err(EngineError::Infrastructure)
        }
    }
}

async fn stop_child(child: &mut Child) {
    let _ = child.start_kill();
    let _ = timeout(CONTROL_TIMEOUT, child.wait()).await;
}

async fn run_attached(
    runtime: &DockerRuntime,
    id: &str,
    name: &str,
    mut child: Child,
    request: ExecuteRequest,
    queue_ms: u64,
    mode: ExecutionMode,
    started: Instant,
    prepare_ms: u64,
) -> Result<ExecutionResult, EngineError> {
    let mut stdin = child.stdin.take().ok_or(EngineError::Infrastructure)?;
    let stdout = child.stdout.take().ok_or(EngineError::Infrastructure)?;
    let stderr = child.stderr.take().ok_or(EngineError::Infrastructure)?;

    let (code_sent, code_status) = oneshot::channel();
    let writer = tokio::spawn(async move {
        if mode == ExecutionMode::Warm {
            let length = (request.code.len() as u32).to_be_bytes();
            if stdin.write_all(&length).await.is_err()
                || stdin.write_all(request.code.as_bytes()).await.is_err()
            {
                return;
            }
        }
        let _ = code_sent.send(());
        let _ = stdin.write_all(request.stdin.as_bytes()).await;
        let _ = stdin.shutdown().await;
    });
    let (overflow, mut overflow_rx) = mpsc::channel(2);
    let keep_open = overflow.clone();
    let mut out = tokio::spawn(capture(stdout, overflow.clone()));
    let mut err = tokio::spawn(capture(stderr, overflow));
    let deadline = tokio::time::sleep_until(started + Duration::from_millis(request.timeout_ms));
    tokio::pin!(deadline);

    #[derive(Clone, Copy)]
    enum End {
        Exited,
        Deadline,
        Output,
        Failed,
    }

    let end = tokio::select! {
        status = child.wait() => {
            if status.is_ok() { End::Exited } else { End::Failed }
        }
        _ = &mut deadline => End::Deadline,
        _ = overflow_rx.recv() => End::Output,
    };
    drop(keep_open);
    // A lost or incomplete warm code frame is infrastructure failure, not a
    // student program error. Wait only after the attached process has exited.
    let dispatch_failed = matches!(end, End::Exited)
        && mode == ExecutionMode::Warm
        && !matches!(timeout(CONTROL_TIMEOUT, code_status).await, Ok(Ok(())));
    writer.abort();

    if !matches!(end, End::Exited) {
        // Stop the actual container, not just the attached Docker CLI.
        // The outer run() always force-removes the uniquely named container.
        let _ = runtime.kill(name).await;
        stop_child(&mut child).await;
    }
    let elapsed_ms = millis(started.elapsed());

    let stdout = finish_capture(&mut out).await;
    let stderr = finish_capture(&mut err).await;
    let stdout = stdout?;
    let stderr = stderr?;
    if matches!(end, End::Failed) || dispatch_failed {
        return Err(EngineError::Infrastructure);
    }

    let truncated = stdout.truncated || stderr.truncated;
    let mut inspect_ms = 0;
    let (verdict, exit_code) = match end {
        End::Deadline => (Verdict::TimeLimitExceeded, None),
        End::Output => (Verdict::OutputLimitExceeded, None),
        End::Failed => return Err(EngineError::Infrastructure),
        End::Exited => {
            let inspected_at = Instant::now();
            let (code, oom) = runtime.inspect_exit(name).await?;
            inspect_ms = millis(inspected_at.elapsed());
            let verdict = if truncated {
                Verdict::OutputLimitExceeded
            } else if oom {
                Verdict::MemoryLimitExceeded
            } else if code == 0 {
                Verdict::Success
            } else {
                Verdict::RuntimeError
            };
            (verdict, Some(code))
        }
    };
    Ok(ExecutionResult {
        id: id.to_owned(),
        verdict,
        exit_code,
        stdout: String::from_utf8_lossy(&stdout.bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr.bytes).into_owned(),
        output_truncated: truncated,
        queue_ms,
        elapsed_ms,
        execution_mode: mode,
        ml_preloaded: false,
        runtime: String::new(),
        sandbox_runtime: runtime.sandbox.name().to_owned(),
        prepare_ms,
        inspect_ms,
        cleanup_ms: 0,
        end_to_end_ms: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_capabilities_fail_closed_in_both_transports() {
        let mut info = serde_json::json!({
            "OSType":"linux", "MemoryLimit":true, "SwapLimit":true,
            "CpuCfsQuota":true, "PidsLimit":true,
            "Runtimes":{"runc":{}, "runsc":{}}
        });
        assert!(validate_daemon_info(&info, SandboxRuntime::Runsc).is_ok());
        // Exercise the actual Bollard model serialization as used in API mode.
        let native: bollard::models::SystemInfo = serde_json::from_value(info.clone()).unwrap();
        let native = serde_json::to_value(native).unwrap();
        assert!(validate_daemon_info(&native, SandboxRuntime::Runsc).is_ok());
        for key in ["MemoryLimit", "SwapLimit", "CpuCfsQuota", "PidsLimit"] {
            let mut broken = info.clone();
            broken[key] = serde_json::Value::Null;
            assert!(validate_daemon_info(&broken, SandboxRuntime::Runsc).is_err());
        }
        info["Runtimes"] = serde_json::json!({"runc":{}});
        assert!(validate_daemon_info(&info, SandboxRuntime::Runsc).is_err());
    }

    #[test]
    fn refill_configuration_is_bounded() {
        for limit in [0, 17] {
            assert!(Engine::new("python:3.11-slim".into(), 1, 0)
                .unwrap()
                .with_refill_limit(limit)
                .is_err());
        }
        assert!(Engine::new("python:3.11-slim".into(), 1, 0)
            .unwrap()
            .with_refill_limit(1)
            .is_ok());
    }

    #[test]
    fn runtime_selection_and_digest_validation() {
        use serde_json::json;
        assert_eq!(
            SandboxRuntime::parse("runsc").unwrap(),
            SandboxRuntime::Runsc
        );
        assert!(SandboxRuntime::parse("default").is_err());
        assert!(SandboxRuntime::parse("--privileged").is_err());
        let info = json!({"Runtimes":{"runc":{"path":"runc"}}});
        assert!(SandboxRuntime::Runc.registered(&info));
        assert!(!SandboxRuntime::Runsc.registered(&info));
        assert!(!SandboxRuntime::Runsc.registered(&json!({})));
        let digest = "a".repeat(64);
        assert!(pinned_image(&format!("sha256:{digest}")));
        assert!(pinned_image(&format!("python@sha256:{digest}")));
        assert!(!pinned_image("python:3.11-slim"));
        assert!(!pinned_image("sha256:bad"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn removal_api_failure_closes_all_lanes() {
        use axum::{body::Body, http::{Request, StatusCode}};
        use tokio::net::UnixListener;
        use tower::ServiceExt;

        struct SocketGuard(std::path::PathBuf);
        impl Drop for SocketGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let path = SocketGuard(std::env::temp_dir().join(
            format!("ryu-fault-{}.sock", Uuid::new_v4().simple())
        ));

        let listener = UnixListener::bind(&path.0).unwrap();
        let host = format!("unix://{}", path.0.display());

        let fault = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 1024];

            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut buffer).await.unwrap();
                assert!(n > 0);
                request.extend_from_slice(&buffer[..n]);
                assert!(request.len() <= 16384);
            }

            let text = String::from_utf8_lossy(&request);
            assert!(text.starts_with("DELETE "));
            assert!(text.contains("/containers/ryu-fault-fixture"));

            let body = r#"{"message":"injected cleanup failure"}"#;

            let response = format!(
                "HTTP/1.1 503 Service Unavailable\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n{}",
                body.len(), body
            );

            stream.write_all(response.as_bytes()).await.unwrap();
            drop(stream);
            listener
        });

        let runtime = Arc::new(DockerRuntime {
            api: Some(Docker::connect_with_local(
                &host, CONTROL_TIMEOUT.as_secs(), API_DEFAULT_VERSION
            ).unwrap()),
            host,
            sandbox: SandboxRuntime::Runsc,
            cleanup_uncertain: AtomicBool::new(false),
        });

        let shared = Arc::new(OnceCell::new());
        shared.set(runtime.clone()).unwrap();

        let slots = Arc::new(Semaphore::new(1));
        let admission = Arc::new(Semaphore::new(2));

        let make_lane = |profile| {
            let mut lane = Engine::new_for_profile(
                format!("sha256:{}", "a".repeat(64)), 1, 1, profile
            ).unwrap();

            lane.runtime = shared.clone();
            lane.slots = slots.clone();
            lane.admission = admission.clone();

            lane.pool = Some(Arc::new(WarmPool {
                runtime: runtime.clone(),
                image: lane.image.clone(),
                memory_mib: profile.warm_memory_mib(),
                profile,
                ml_preload: false,
                target: 1,
                refill_limit: 1,
                prepare_slots: Semaphore::new(1),
                state: Mutex::new(PoolState::default()),
                changed: Notify::new(),
            }));

            lane
        };

        let multi = MultiEngine {
            python: make_lane(RuntimeProfile::Python),
            numpy: make_lane(RuntimeProfile::Numpy),
            torch: make_lane(RuntimeProfile::Ml),
            memory_ceiling_mib: 3840,
        };

        assert!(runtime.require_clean().is_ok());

        let result = ExecutionResult {
            id: "fault-fixture".into(),
            verdict: Verdict::Success,
            exit_code: Some(0),
            stdout: "42".into(),
            stderr: String::new(),
            output_truncated: false,
            queue_ms: 0,
            elapsed_ms: 10,
            execution_mode: ExecutionMode::Warm,
            ml_preloaded: false,
            runtime: "python".into(),
            sandbox_runtime: "runsc".into(),
            prepare_ms: 0,
            inspect_ms: 0,
            cleanup_ms: 0,
            end_to_end_ms: 0,
        };

        assert!(matches!(
            cleanup_result(&runtime, "ryu-fault-fixture", Ok(result)).await,
            Err(EngineError::Infrastructure)
        ));

        let listener = timeout(Duration::from_secs(5), fault)
            .await.unwrap().unwrap();

        assert!(runtime.require_clean().is_err());

        for lane in [&multi.python, &multi.numpy, &multi.torch] {
            let pool = lane.pool.as_ref().unwrap();
            pool.replenish().await;
            assert_eq!(pool.state.lock().await.pending, 0);
        }

        let stats = multi.stats().await;
        assert_eq!(stats["cleanup_uncertain"].as_bool(), Some(true));

        let token = "a".repeat(64);
        let auth = format!("Bearer {token}");

        let app = crate::api::multi_router(
            multi,
            crate::api::ApiToken::parse(&token).unwrap()
        );

        for (lane, memory) in [
            ("python", 256), ("numpy", 512), ("torch", 1024)
        ] {
            assert_eq!(
                stats["pools"][lane]["cleanup_uncertain"].as_bool(),
                Some(true)
            );

            let response = app.clone().oneshot(
                Request::post(format!("/v1/execute/{lane}"))
                    .header("authorization", auth.as_str())
                    .header("content-type", "application/json")
                    .body(Body::from(format!(
                        r#"{{"code":"print(42)","memory_mib":{memory},"timeout_ms":3000}}"#
                    ))).unwrap()
            ).await.unwrap();

            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }

        let health = app.oneshot(
            Request::get("/health")
                .header("authorization", auth.as_str())
                .body(Body::empty()).unwrap()
        ).await.unwrap();

        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);

        assert!(timeout(
            Duration::from_millis(100), listener.accept()
        ).await.is_err());

        println!("PASS: cleanup failure blocks all three lanes");
    }

    #[tokio::test]
    async fn cleanup_latch_rejects_new_execution_without_docker() {
        let runtime = DockerRuntime {
            host: "unused".into(),
            api: None,
            sandbox: SandboxRuntime::Runc,
            cleanup_uncertain: AtomicBool::new(true),
        };
        assert!(runtime.require_clean().is_err());
        let engine = Engine::new("python:3.11-slim".into(), 1, 0).unwrap();
        engine.runtime.set(Arc::new(runtime)).unwrap();
        let res = engine
            .execute(ExecuteRequest {
                code: "pass".into(),
                stdin: "".into(),
                timeout_ms: 100,
                memory_mib: 256,
            })
            .await;
        assert!(matches!(res, Err(EngineError::Infrastructure)));
        assert_eq!(
            engine.stats().await["cleanup_uncertain"].as_bool(),
            Some(true)
        );
        assert!(engine.check_runtime().await.is_err());
    }

    #[test]
    fn rejects_nonlocal_docker_endpoints() {
        assert!(!is_local_endpoint("tcp://localhost:2375"));
        assert!(!is_local_endpoint("ssh://root@example.com"));
        assert!(!is_local_endpoint("npipe:////remote/pipe/docker_engine"));
        assert!(!is_local_endpoint("unix://relative.sock"));
        #[cfg(windows)]
        assert!(is_local_endpoint(
            "npipe:////./pipe/dockerDesktopLinuxEngine"
        ));
        #[cfg(unix)]
        assert!(is_local_endpoint("unix:///var/run/docker.sock"));
    }

    #[test]
    fn verifies_daemon_exit_state() {
        use serde_json::json;
        let exited = json!({"Status":"exited","ExitCode":137,"OOMKilled":true});
        assert_eq!(parse_exit_state(&exited).unwrap(), (137, true));
        // Bollard must preserve status, exit code and OOM when serializing its model.
        let typed: bollard::models::ContainerState = serde_json::from_value(exited).unwrap();
        assert_eq!(
            parse_exit_state(&serde_json::to_value(typed).unwrap()).unwrap(),
            (137, true)
        );
        assert!(
            parse_exit_state(&json!({"Status":"running","ExitCode":0,"OOMKilled":false})).is_err()
        );
        assert!(parse_exit_state(&json!({"Status":"exited","ExitCode":0})).is_err());
        assert!(parse_exit_state(
            &json!({"Status":"exited","ExitCode":2147483648_i64,"OOMKilled":false})
        )
        .is_err());
    }

    #[tokio::test]
    async fn capture_caps_output() {
        let bytes = vec![b'a'; MAX_OUTPUT_BYTES + 1024];
        let (tx, mut rx) = mpsc::channel(2);
        let result = capture(bytes.as_slice(), tx).await.unwrap();
        assert_eq!(result.bytes.len(), MAX_OUTPUT_BYTES);
        assert!(result.truncated);
        assert_eq!(rx.recv().await, Some(()));
    }

    #[tokio::test]
    async fn capture_preserves_normal_output() {
        let (tx, _rx) = mpsc::channel(2);
        let result = capture(&b"hello"[..], tx).await.unwrap();
        assert_eq!(result.bytes.as_slice(), b"hello");
        assert!(!result.truncated);
    }

    #[tokio::test]
    async fn pool_rejects_targets_above_standby_limit() {
        let e = Engine::new("python:3.11-slim".into(), 1, 0).unwrap();
        assert!(e.with_warm_pool(MAX_WARM_STANDBY + 1).await.is_err());
    }

    #[tokio::test]
    async fn ml_configuration_is_bounded_before_docker() {
        let e = Engine::new_for_profile("ryu-ml:0.4.0".into(), 2, 0, RuntimeProfile::Ml).unwrap();
        let stats = e.stats().await;
        assert_eq!(stats["warm_memory_mib"].as_u64(), Some(1024));
        assert_eq!(stats["max_memory_mib"].as_u64(), Some(2048));
        assert_eq!(stats["runtime_profile"].as_str(), Some("ml"));
        assert!(e.with_warm_pool(5).await.is_err());
        assert!(Engine::new_for_profile("ryu-ml:0.4.0".into(), 5, 0, RuntimeProfile::Ml).is_err());
    }

    #[tokio::test]
    async fn preload_configuration_requires_ml_and_standby() {
        assert!(Engine::new("python:3.11-slim".into(), 1, 0)
            .unwrap()
            .with_ml_preload(true)
            .is_err());
        let e = Engine::new_for_profile("ryu-ml:0.4.0".into(), 1, 0, RuntimeProfile::Ml)
            .unwrap()
            .with_ml_preload(true)
            .unwrap();
        assert_eq!(e.stats().await["ml_preload"].as_bool(), Some(true));
        assert!(e.with_warm_pool(0).await.is_err());
    }

    #[test]
    fn multi_memory_budget_is_global() {
        let mut config = MultiConfig {
            python_image: "python:3.11-slim".into(),
            numpy_image: "ryu-ml:0.4.0".into(),
            torch_image: "ryu-ml:0.4.0".into(),
            workers: 2,
            queue: 16,
            python_pool: 2,
            numpy_pool: 2,
            torch_pool: 2,
        };
        assert_eq!(config.memory_ceiling_mib().unwrap(), 7680);
        config.torch_pool = 3;
        assert!(config.memory_ceiling_mib().is_err());
        config.torch_pool = 2;
        config.workers = 3;
        assert!(config.memory_ceiling_mib().is_err());
        config.workers = usize::MAX;
        assert!(config.memory_ceiling_mib().is_err());
    }

    #[test]
    fn rejects_invalid_configuration() {
        assert!(Engine::new("python:3.11-slim".into(), 0, 10).is_err());
        assert!(Engine::new("--privileged".into(), 2, 10).is_err());
        assert!(Engine::new("python:3.11-slim".into(), 2, 257).is_err());
    }
}
