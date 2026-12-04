//! Opt-in Linux checkpoint client. The privileged local launcher owns each
//! single-use sandbox, including cleanup if the HTTP client disconnects.
use crate::model::{EngineError, ExecuteRequest, ExecutionMode, ExecutionResult, RuntimeProfile};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{path::PathBuf, sync::Arc, time::{Duration, Instant}};
use tokio::{io::{AsyncReadExt, AsyncWriteExt}, net::UnixStream, sync::Semaphore, time::timeout};

const MAX_WIRE: usize = 1_300_000;
const RPC_DEADLINE: Duration = Duration::from_secs(100);
const QUEUE_DEADLINE: Duration = Duration::from_secs(30);
const FIXED_MEMORY: u32 = 1024;

#[derive(Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request<'a> {
    Health,
    Execute { request: &'a ExecuteRequest },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    protocol: u32,
    status: String,
    #[serde(default)]
    result: Option<ExecutionResult>,
}

#[derive(Clone)]
pub struct CheckpointEngine {
    socket: Arc<PathBuf>,
    workers: usize,
    queue: usize,
    slots: Arc<Semaphore>,
    admitted: Arc<Semaphore>,
}

impl CheckpointEngine {
    pub fn new(socket: PathBuf, workers: usize, queue: usize) -> Result<Self, EngineError> {
        if !socket.is_absolute() || !(1..=4).contains(&workers) || queue > 32 {
            return Err(EngineError::Invalid("checkpoint requires an absolute local socket, 1–4 workers and queue 0–32"));
        }
        Ok(Self {
            socket: Arc::new(socket),
            workers, queue,
            slots: Arc::new(Semaphore::new(workers)),
            admitted: Arc::new(Semaphore::new(workers + queue)),
        })
    }

    async fn rpc(&self, request: Request<'_>) -> Result<Reply, EngineError> {
        timeout(RPC_DEADLINE, async {
            let mut stream = UnixStream::connect(self.socket.as_path()).await.map_err(|_| EngineError::Infrastructure)?;
            // A user-controlled local socket must never impersonate the privileged launcher.
            if stream.peer_cred().map_err(|_| EngineError::Infrastructure)?.uid() != 0 {
                return Err(EngineError::Infrastructure);
            }
            let body = serde_json::to_vec(&request).map_err(|_| EngineError::Infrastructure)?;
            if body.len() > MAX_WIRE {
                return Err(EngineError::Invalid("checkpoint request is too large"));
            }
            stream.write_u32(body.len() as u32).await.map_err(|_| EngineError::Infrastructure)?;
            stream.write_all(&body).await.map_err(|_| EngineError::Infrastructure)?;
            stream.shutdown().await.map_err(|_| EngineError::Infrastructure)?;
            let size = stream.read_u32().await.map_err(|_| EngineError::Infrastructure)? as usize;
            if size == 0 || size > MAX_WIRE { return Err(EngineError::Infrastructure); }
            let mut bytes = vec![0; size];
            stream.read_exact(&mut bytes).await.map_err(|_| EngineError::Infrastructure)?;
            let response: Reply = serde_json::from_slice(&bytes).map_err(|_| EngineError::Infrastructure)?;
            if response.protocol != 1 { return Err(EngineError::Infrastructure); }
            Ok(response)
        }).await.map_err(|_| EngineError::Infrastructure)?
    }

    pub async fn check_runtime(&self) -> Result<(), EngineError> {
        let reply = timeout(Duration::from_secs(5), self.rpc(Request::Health)).await
            .map_err(|_| EngineError::Infrastructure)??;
        if reply.status == "ok" && reply.result.is_none() { Ok(()) } else { Err(EngineError::Infrastructure) }
    }

    pub async fn stats(&self) -> Value {
        let running = self.workers - self.slots.available_permits();
        let outstanding = self.workers + self.queue - self.admitted.available_permits();
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "runtime_profile":"ml",
            "sandbox_runtime":"runsc",
            "checkpoint":true,
            "memory_mib":FIXED_MEMORY,
            "workers":self.workers,
            "queue_capacity":self.queue,
            "running":running,
            "queued":outstanding.saturating_sub(running)
        })
    }

    pub async fn execute(&self, request: ExecuteRequest) -> Result<ExecutionResult, EngineError> {
        request.validate_for(RuntimeProfile::Ml)?;
        if request.memory_mib != FIXED_MEMORY {
            return Err(EngineError::Invalid("checkpoint currently requires memory_mib=1024"));
        }
        let admitted = self.admitted.clone().try_acquire_owned().map_err(|_| EngineError::Busy)?;
        let engine = self.clone();
        let started = Instant::now();
        // This task owns admission until the launcher returns, even if the
        // original HTTP connection is cancelled.
        tokio::spawn(async move {
            let _admitted = admitted;
            let _worker = timeout(QUEUE_DEADLINE, engine.slots.clone().acquire_owned()).await
                .map_err(|_| EngineError::QueueTimeout)?.map_err(|_| EngineError::Infrastructure)?;
            let queue_ms = started.elapsed().as_millis() as u64;
            let response = engine.rpc(Request::Execute { request: &request }).await?;
            match response.status.as_str() {
                "ok" => {
                    let mut result = response.result.ok_or(EngineError::Infrastructure)?;
                    if result.execution_mode != ExecutionMode::Checkpoint
                        || !result.ml_preloaded || result.sandbox_runtime != "runsc"
                        || result.runtime != "ml" || result.stdout.len() + result.stderr.len() > 3 * crate::model::MAX_OUTPUT_BYTES {
                        return Err(EngineError::Infrastructure);
                    }
                    result.queue_ms = queue_ms;
                    result.end_to_end_ms = started.elapsed().as_millis() as u64;
                    Ok(result)
                },
                "busy" => Err(EngineError::Busy),
                "invalid" => Err(EngineError::Invalid("invalid checkpoint request")),
                _ => Err(EngineError::Infrastructure),
            }
        }).await.map_err(|_| EngineError::Infrastructure)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn limits_and_missing_socket_fail_closed() {
        assert!(CheckpointEngine::new(PathBuf::from("relative"), 1, 0).is_err());
        assert!(CheckpointEngine::new(PathBuf::from("/unavailable"), 5, 0).is_err());
        let engine = CheckpointEngine::new(PathBuf::from("/ryu-test-no-socket"), 1, 0).unwrap();
        let req = ExecuteRequest { code:"pass".into(), stdin:String::new(), timeout_ms:100, memory_mib:512 };
        assert!(matches!(engine.execute(req).await, Err(EngineError::Invalid(_))));
        assert!(engine.check_runtime().await.is_err());
    }
}
