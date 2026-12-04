use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MAX_CODE_BYTES: usize = 64 * 1024;
pub const MAX_STDIN_BYTES: usize = 128 * 1024;
pub const MAX_OUTPUT_BYTES: usize = 64 * 1024;
pub const MAX_TIMEOUT_MS: u64 = 15_000;
pub const MAX_MEMORY_MIB: u32 = 512;
pub const ML_MAX_MEMORY_MIB: u32 = 2048;
pub const ML_MEMORY_BUDGET_MIB: usize = 8192;

/// Trusted operator configuration; clients cannot select a runtime image or profile.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeProfile {
    #[default]
    Python,
    Numpy,
    Ml,
}

impl RuntimeProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Numpy => "numpy",
            Self::Ml => "ml",
        }
    }

    pub fn default_image(self) -> &'static str {
        match self {
            Self::Python => "python:3.11-slim",
            Self::Numpy | Self::Ml => "ryu-ml:0.4.0",
        }
    }

    pub fn max_memory_mib(self) -> u32 {
        match self {
            Self::Python => MAX_MEMORY_MIB,
            Self::Numpy => 1024,
            Self::Ml => ML_MAX_MEMORY_MIB,
        }
    }

    pub fn warm_memory_mib(self) -> u32 {
        match self {
            Self::Python => 256,
            Self::Numpy => 512,
            Self::Ml => 1024,
        }
    }

    pub fn validate_capacity(self, workers: usize, standby: usize) -> Result<(), EngineError> {
        if !(1..=64).contains(&workers) || standby > 16 {
            return Err(EngineError::Invalid(
                "workers must be 1–64 and warm pool 0–16",
            ));
        }
        if self != Self::Python {
            // Sum configured cgroup ceilings of active and unused/preparing containers.
            // This is not a limit on daemon/host memory or leaked containers.
            let budget = workers * self.max_memory_mib() as usize
                + standby * self.warm_memory_mib() as usize;
            if budget > ML_MEMORY_BUDGET_MIB {
                return Err(EngineError::Invalid(
                    "ML worker + standby memory budget exceeds 8192 MiB",
                ));
            }
        }
        Ok(())
    }
}

fn default_timeout() -> u64 {
    3_000
}

fn default_memory() -> u32 {
    256
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecuteRequest {
    pub code: String,
    #[serde(default)]
    pub stdin: String,
    #[serde(default = "default_timeout")]
    pub timeout_ms: u64,
    #[serde(default = "default_memory")]
    pub memory_mib: u32,
}

impl ExecuteRequest {
    pub fn validate(&self) -> Result<(), EngineError> {
        self.validate_for(RuntimeProfile::Python)
    }

    pub fn validate_for(&self, profile: RuntimeProfile) -> Result<(), EngineError> {
        if self.code.trim().is_empty() || self.code.len() > MAX_CODE_BYTES {
            return Err(EngineError::Invalid("code must contain 1–65536 bytes"));
        }
        if self.code.contains('\0') {
            return Err(EngineError::Invalid("code must not contain NUL bytes"));
        }
        if self.stdin.len() > MAX_STDIN_BYTES {
            return Err(EngineError::Invalid("stdin must not exceed 131072 bytes"));
        }
        if !(100..=MAX_TIMEOUT_MS).contains(&self.timeout_ms) {
            return Err(EngineError::Invalid("timeout_ms must be 100–15000"));
        }
        if !(32..=profile.max_memory_mib()).contains(&self.memory_mib) {
            return Err(EngineError::Invalid(match profile {
                RuntimeProfile::Python => "memory_mib must be 32–512 for the Python profile",
                RuntimeProfile::Numpy => "memory_mib must be 32–1024 for the NumPy profile",
                RuntimeProfile::Ml => "memory_mib must be 32–2048 for the ML profile",
            }));
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Success,
    RuntimeError,
    TimeLimitExceeded,
    MemoryLimitExceeded,
    OutputLimitExceeded,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    #[default]
    Cold,
    Warm,
    Checkpoint,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExecutionResult {
    pub id: String,
    pub verdict: Verdict,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub output_truncated: bool,
    pub queue_ms: u64,
    /// Wall-clock time from job dispatch through completion or forced stop.
    pub elapsed_ms: u64,
    #[serde(default)]
    pub execution_mode: ExecutionMode,
    /// True only when this job used an actual preloaded single-use standby.
    #[serde(default)]
    pub ml_preloaded: bool,
    /// Server-selected runtime lane/profile, not a claim made by user code.
    #[serde(default)]
    pub runtime: String,
    /// Operator-selected Docker runtime, verified via daemon metadata.
    #[serde(default)]
    pub sandbox_runtime: String,
    #[serde(default)]
    pub prepare_ms: u64,
    #[serde(default)]
    pub inspect_ms: u64,
    #[serde(default)]
    pub cleanup_ms: u64,
    #[serde(default)]
    pub end_to_end_ms: u64,
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("execution queue is full")]
    Busy,
    #[error("execution queue wait expired")]
    QueueTimeout,
    #[error("execution infrastructure unavailable")]
    Infrastructure,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> ExecuteRequest {
        ExecuteRequest {
            code: "print(42)".into(),
            stdin: String::new(),
            timeout_ms: 3000,
            memory_mib: 256,
        }
    }

    #[test]
    fn valid_defaults() {
        assert!(request().validate().is_ok());
    }

    #[test]
    fn rejects_empty_code_and_nul() {
        let mut req = request();
        req.code = " ".into();
        assert!(req.validate().is_err());
        req.code = "print('\0')".into();
        assert!(req.validate().is_err());
    }

    #[test]
    fn validates_byte_limits() {
        let mut req = request();
        req.code = "é".repeat(MAX_CODE_BYTES / 2 + 1);
        assert!(req.validate().is_err());
        req.code = "print(42)".into();
        req.stdin = "a".repeat(MAX_STDIN_BYTES + 1);
        assert!(req.validate().is_err());
    }

    #[test]
    fn rejects_unbounded_limits() {
        let mut req = request();
        req.timeout_ms = MAX_TIMEOUT_MS + 1;
        assert!(req.validate().is_err());
        req.timeout_ms = 100;
        req.memory_mib = 1024;
        assert!(req.validate().is_err());
    }

    #[test]
    fn memory_profiles_are_bounded() {
        let mut req = request();
        req.memory_mib = 1024;
        assert!(req.validate().is_err());
        assert!(req.validate_for(RuntimeProfile::Ml).is_ok());
        req.memory_mib = 2048;
        assert!(req.validate_for(RuntimeProfile::Ml).is_ok());
        req.memory_mib = 2049;
        assert!(req.validate_for(RuntimeProfile::Ml).is_err());
        req.memory_mib = 31;
        assert!(req.validate_for(RuntimeProfile::Ml).is_err());
        assert!(RuntimeProfile::Ml.validate_capacity(2, 4).is_ok());
        assert!(RuntimeProfile::Ml.validate_capacity(2, 5).is_err());
        assert!(RuntimeProfile::Ml.validate_capacity(5, 0).is_err());
        assert!(RuntimeProfile::Python.validate_capacity(64, 16).is_ok());
    }

    #[test]
    fn rejects_unknown_fields() {
        assert!(
            serde_json::from_str::<ExecuteRequest>(r#"{"code":"pass","network":true}"#).is_err()
        );
    }
}
