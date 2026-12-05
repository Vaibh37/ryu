use ryu_exec::{
    api,
    engine::{Engine, MultiConfig, MultiEngine},
    model::{ExecuteRequest, RuntimeProfile},
};
use std::{env, error::Error, net::SocketAddr, path::Path};
use tracing_subscriber::EnvFilter;

fn config_usize(key: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match env::var(key) {
        Ok(value) => Ok(value.parse()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn engine() -> Result<Engine, Box<dyn Error>> {
    let profile = match env::var("RYU_PROFILE") {
        Ok(value) if value == "python" => RuntimeProfile::Python,
        Ok(value) if value == "ml" => RuntimeProfile::Ml,
        Ok(value) if value == "numpy" => RuntimeProfile::Numpy,
        Err(env::VarError::NotPresent) => RuntimeProfile::Python,
        Ok(_) => {
            return Err("RYU_PROFILE must be python, numpy or ml (multi is serve-only)".into())
        }
        Err(error) => return Err(error.into()),
    };
    let image = match env::var("RYU_IMAGE") {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => profile.default_image().into(),
        Err(error) => return Err(error.into()),
    };
    let preload = match env::var("RYU_ML_PRELOAD") {
        Ok(value) if value == "1" => true,
        Ok(value) if value == "0" => false,
        Err(env::VarError::NotPresent) => false,
        Ok(_) => return Err("RYU_ML_PRELOAD must be 0 or 1".into()),
        Err(error) => return Err(error.into()),
    };
    Ok(Engine::new_for_profile(
        image,
        config_usize("RYU_WORKERS", 2)?,
        config_usize("RYU_QUEUE", 16)?,
        profile,
    )?
    .with_ml_preload(preload)?)
}

fn multi_config() -> Result<MultiConfig, Box<dyn Error>> {
    let torch_image = env::var("RYU_MULTI_ML_IMAGE").unwrap_or_else(|_| "ryu-ml:0.4.0".into());
    Ok(MultiConfig {
        python_image: env::var("RYU_MULTI_PYTHON_IMAGE")
            .unwrap_or_else(|_| "python:3.11-slim".into()),
        numpy_image: env::var("RYU_MULTI_NUMPY_IMAGE").unwrap_or_else(|_| torch_image.clone()),
        torch_image,
        workers: config_usize("RYU_WORKERS", 2)?,
        queue: config_usize("RYU_QUEUE", 16)?,
        python_pool: config_usize("RYU_MULTI_PYTHON_POOL", 2)?,
        numpy_pool: config_usize("RYU_MULTI_NUMPY_POOL", 2)?,
        torch_pool: config_usize("RYU_MULTI_TORCH_POOL", 2)?,
    })
}

// Serialize executable entry points for the trusted service account.
// Never delete the lock file while an instance may be running.
fn acquire_process_lock() -> Result<std::fs::File, Box<dyn Error>> {
    let home = env::var_os(if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "HOME"
    }).ok_or("Cannot resolve service state directory")?;

    let directory = if cfg!(windows) {
        Path::new(&home).join("Ryu")
    } else {
        Path::new(&home).join(".local/share/Ryu")
    };

    std::fs::create_dir_all(&directory)?;
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("daemon.lock"))?;

    lock.try_lock().map_err(|_| {
        "Ryū process lock unavailable; another instance may be active"
    })?;

    Ok(lock)
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};

        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {},
                    _ = terminate.recv() => {},
                }
            }
            Err(error) => {
                tracing::error!(%error, "Cannot register shutdown signal");
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        #[cfg(target_os = "linux")]
        [verb] if verb == "serve-checkpoint" => {
            let token = api::ApiToken::parse(
                &env::var("RYU_API_TOKEN").map_err(|_| "RYU_API_TOKEN is required")?,
            )?;
            let addr: SocketAddr = env::var("RYU_BIND")
                .unwrap_or_else(|_| "127.0.0.1:8090".into()).parse()?;
            if !addr.ip().is_loopback() {
                return Err("checkpoint service requires loopback binding".into());
            }
            let _process_lock = acquire_process_lock()?;
            let socket = env::var("RYU_CHECKPOINT_SOCKET")
                .map_err(|_| "RYU_CHECKPOINT_SOCKET is required")?;
            let engine = ryu_exec::checkpoint::CheckpointEngine::new(
                socket.into(), config_usize("RYU_WORKERS", 2)?, config_usize("RYU_QUEUE", 16)?,
            )?;
            engine.check_runtime().await?;
            let listener = tokio::net::TcpListener::bind(addr).await?;
            tracing::info!(%addr, "Ryū experimental checkpoint API listening");
            axum::serve(listener, api::checkpoint_router(engine, token))
                .with_graceful_shutdown(shutdown_signal())
                .await?;
        }
        [verb] if verb == "serve" => {
            let token = api::ApiToken::parse(
                &env::var("RYU_API_TOKEN").map_err(|_| "RYU_API_TOKEN is required to serve")?,
            )?;
            let addr: SocketAddr = env::var("RYU_BIND")
                .unwrap_or_else(|_| "127.0.0.1:8090".into())
                .parse()?;
            if !addr.ip().is_loopback() {
                return Err(
                    "RYU_BIND must be a loopback address; direct public exposure is unsupported"
                        .into(),
                );
            }
            let _process_lock = acquire_process_lock()?;
            if env::var("RYU_PROFILE").ok().as_deref() == Some("multi") {
                let config = multi_config()?;
                config.memory_ceiling_mib()?;
                let listener = tokio::net::TcpListener::bind(addr).await?;
                let torch_refill_limit =
                    config_usize("RYU_TORCH_REFILL_LIMIT", config.torch_pool)?;
                let multi =
                    MultiEngine::start_with_torch_refill_limit(config, torch_refill_limit).await?;
                tracing::info!(%addr, "Ryu multi-runtime listening");
                let served = axum::serve(listener, api::multi_router(multi.clone(), token))
                    .with_graceful_shutdown(shutdown_signal())
                    .await;
                multi.shutdown().await?;
                served?;
                return Ok(());
            }
            let base = engine()?;
            let workers = config_usize("RYU_WORKERS", 2)?;
            let default_pool = match base.profile() {
                RuntimeProfile::Python => workers.min(16),
                RuntimeProfile::Numpy | RuntimeProfile::Ml => {
                    ((ryu_exec::model::ML_MEMORY_BUDGET_MIB
                        - workers * base.profile().max_memory_mib() as usize)
                        / base.profile().warm_memory_mib() as usize)
                        .min(workers)
                        .min(2)
                }
            };
            let pool_size = config_usize("RYU_WARM_POOL", default_pool)?;
            base.profile().validate_capacity(workers, pool_size)?;
            if env::var("RYU_SANDBOX_RUNTIME").ok().as_deref() == Some("runsc") && pool_size == 0 {
                return Err(
                    "runsc serve requires a nonzero warm pool for startup verification".into(),
                );
            }
            if base.ml_preload() && pool_size == 0 {
                return Err("RYU_ML_PRELOAD=1 requires a nonzero warm pool".into());
            }
            base.check_runtime().await?;
            let listener = tokio::net::TcpListener::bind(addr).await?;
            base.require_empty_managed_daemon().await?;
            let engine = base.with_warm_pool(pool_size).await?;
            tracing::info!(%addr, "Ryu listening");
            let served = axum::serve(listener, api::router(engine.clone(), token))
                .with_graceful_shutdown(shutdown_signal())
                .await;
            engine.shutdown().await?;
            served?;
        }
        [verb, file] if verb == "run" => {
            let _process_lock = acquire_process_lock()?;
            let code = tokio::fs::read_to_string(Path::new(file)).await?;
            let engine = engine()?;
            if engine.ml_preload() {
                return Err("ML preloading is serve-only; set RYU_ML_PRELOAD=0 for run".into());
            }
            engine.check_runtime().await?;
            engine.require_empty_managed_daemon().await?;
            let result = engine
                .execute(ExecuteRequest {
                    code,
                    stdin: String::new(),
                    timeout_ms: if engine.profile() != RuntimeProfile::Python {
                        15000
                    } else {
                        3000
                    },
                    memory_mib: engine.profile().warm_memory_mib(),
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        [] => print_help(),
        [arg] if arg == "--help" || arg == "-h" => print_help(),
        [arg] if arg == "--version" || arg == "-V" => println!("ryu {}", env!("CARGO_PKG_VERSION")),
        _ => return Err("usage: ryu serve | ryu serve-checkpoint | ryu run <python-file> | ryu --help".into()),
    }
    Ok(())
}

fn print_help() {
    println!("Ryū v{}\n\n  ryu serve             Start the local execution API\n  ryu serve-checkpoint  Start opt-in experimental Linux checkpoint API\n  ryu run <file.py>     Execute a Python file\n  ryu --version         Print version\n\nConfiguration: RYU_API_TOKEN (serve required), RYU_SANDBOX_RUNTIME, RYU_PROFILE, RYU_ML_PRELOAD, RYU_IMAGE, RYU_WORKERS, RYU_QUEUE, RYU_WARM_POOL, RYU_DOCKER_CONTROL, RYU_BIND, RUST_LOG\nMulti: RYU_MULTI_PYTHON_IMAGE, RYU_MULTI_ML_IMAGE, RYU_MULTI_NUMPY_IMAGE, RYU_MULTI_PYTHON_POOL, RYU_MULTI_NUMPY_POOL, RYU_MULTI_TORCH_POOL, RYU_TORCH_REFILL_LIMIT", env!("CARGO_PKG_VERSION"));
}
