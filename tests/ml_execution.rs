//! Opt-in tests for a previously built trusted local ML runtime image.
use ryu_exec::{
    engine::Engine,
    model::{ExecuteRequest, ExecutionMode, RuntimeProfile, Verdict},
};

fn request(code: &str, memory_mib: u32) -> ExecuteRequest {
    ExecuteRequest {
        code: code.into(),
        stdin: String::new(),
        timeout_ms: 15000,
        memory_mib,
    }
}

#[tokio::test]
#[ignore = "requires Linux Docker and the built ML image"]
async fn ml_packages_and_memory_profiles() {
    let image = std::env::var("RYU_IMAGE").unwrap_or_else(|_| "ryu-ml:0.4.0".into());
    let engine = Engine::new_for_profile(image, 1, 1, RuntimeProfile::Ml).unwrap();
    engine.check_runtime().await.unwrap();
    let engine = engine.with_warm_pool(1).await.unwrap();

    let warm = engine
        .execute(request(
            r#"import numpy as np
import torch
import os
assert os.getuid() == 65534
from pathlib import Path
p = Path("/sys/fs/cgroup/memory.max")
if not p.is_file():
    p = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
assert int(p.read_text()) == 1024 * 1024 * 1024
assert torch.version.cuda is None
assert np.__version__ == "2.4.6"
assert torch.__version__ == "2.15.0+cpu"
a = np.array([1.,2.,3.])
assert float(a @ a) == 14.0
x = torch.tensor([1.,2.,3.], requires_grad=True)
(x*x).sum().backward()
assert x.grad.tolist() == [2.,4.,6.]
open("/tmp/ryu-ml-test","w").write("single-use")
print("ml-ok")"#,
            1024,
        ))
        .await;
    let fresh = engine
        .execute(request(
            r#"import os
assert not os.path.exists("/tmp/ryu-ml-test")
assert not os.path.exists("/var/run/docker.sock")
try:
    open("/etc/ryu-ml-test", "w")
except OSError:
    pass
else:
    raise AssertionError("root writable")
print("fresh")"#,
            1024,
        ))
        .await;
    let cold = engine
        .execute(request(
            r#"from pathlib import Path
p = Path("/sys/fs/cgroup/memory.max")
if not p.is_file():
    p = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
assert int(p.read_text()) == 2048 * 1024 * 1024
print("limit-ok")"#,
            2048,
        ))
        .await;
    let shutdown = engine.shutdown().await;
    shutdown.unwrap();
    let warm = warm.unwrap();
    assert_eq!(warm.verdict, Verdict::Success, "{}", warm.stderr);
    assert_eq!(warm.execution_mode, ExecutionMode::Warm);
    assert_eq!(warm.stdout.trim(), "ml-ok");
    let fresh = fresh.unwrap();
    assert_eq!(fresh.verdict, Verdict::Success, "{}", fresh.stderr);
    assert_eq!(fresh.execution_mode, ExecutionMode::Warm);
    assert_eq!(fresh.stdout.trim(), "fresh");
    let cold = cold.unwrap();
    assert_eq!(cold.verdict, Verdict::Success, "{}", cold.stderr);
    assert_eq!(cold.execution_mode, ExecutionMode::Cold);
    assert_eq!(cold.stdout.trim(), "limit-ok");
    assert_eq!(engine.stats().await["warm_ready"].as_u64(), Some(0));
    assert_eq!(engine.stats().await["warm_preparing"].as_u64(), Some(0));
}
