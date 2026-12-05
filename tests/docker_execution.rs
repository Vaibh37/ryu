//! Opt-in Linux Docker integration tests. Run with cargo test --test docker_execution -- --ignored.
use ryu_exec::{
    engine::Engine,
    model::{EngineError, ExecuteRequest, Verdict, MAX_OUTPUT_BYTES},
};

fn request(code: &str) -> ExecuteRequest {
    ExecuteRequest {
        code: code.into(),
        stdin: String::new(),
        timeout_ms: 5000,
        memory_mib: 128,
    }
}

async fn engine(workers: usize, queue: usize) -> Engine {
    let image = std::env::var("RYU_IMAGE").unwrap_or_else(|_| "python:3.11-slim".into());
    let engine = Engine::new(image, workers, queue).unwrap();
    engine
        .check_runtime()
        .await
        .expect("Docker with Linux resource limits and a locally pulled Python image");
    engine
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn executes_and_reads_stdin() {
    let e = engine(1, 0).await;
    let mut req = request("import sys\nprint(sum(map(int, sys.stdin.read().split())))");
    req.stdin = "10 20 12\n".into();
    let result = e.execute(req).await.unwrap();
    assert_eq!(result.verdict, Verdict::Success);
    assert_eq!(result.stdout.trim(), "42");
    assert_eq!(result.exit_code, Some(0));
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn reports_runtime_error() {
    let e = engine(1, 0).await;
    let result = e
        .execute(request("raise ValueError('test')"))
        .await
        .unwrap();
    assert_eq!(result.verdict, Verdict::RuntimeError);
    assert!(result.stderr.contains("ValueError"));
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn stops_infinite_loop_and_releases_slot() {
    let e = engine(1, 0).await;
    let mut req = request("while True: pass");
    req.timeout_ms = 1000;
    let result = e.execute(req).await.unwrap();
    assert_eq!(result.verdict, Verdict::TimeLimitExceeded);
    assert_eq!(
        e.execute(request("print(42)")).await.unwrap().verdict,
        Verdict::Success
    );
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn caps_output() {
    let e = engine(1, 0).await;
    let result = e
        .execute(request("while True: print('x' * 8192)"))
        .await
        .unwrap();
    assert_eq!(result.verdict, Verdict::OutputLimitExceeded);
    assert!(result.output_truncated);
    assert!(result.stdout.len() <= MAX_OUTPUT_BYTES);
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn filesystem_and_user_are_restricted() {
    let e = engine(1, 0).await;
    let result = e.execute(request(
        "import os\nassert os.getuid() == 65534\nassert not os.path.exists('/var/run/docker.sock')\ntry:\n open('/etc/ryu-test','w')\n raise AssertionError('root writable')\nexcept OSError:\n pass\nopen('/tmp/ryu-test','w').write('ok')\nprint('restricted')",
    )).await.unwrap();
    assert_eq!(result.verdict, Verdict::Success);
    assert_eq!(result.stdout.trim(), "restricted");
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn network_is_disabled() {
    let e = engine(1, 0).await;
    let result = e.execute(request(
        "import socket\ns = socket.socket()\ns.settimeout(1)\ntry:\n s.connect(('192.0.2.1', 443))\nexcept OSError:\n print('blocked')\nelse:\n raise AssertionError('unexpected connectivity')",
    )).await.unwrap();
    assert_eq!(result.verdict, Verdict::Success);
    assert_eq!(result.stdout.trim(), "blocked");
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn rejects_overload() {
    let e = engine(1, 0).await;
    let mut req = request("import time; time.sleep(2)");
    req.timeout_ms = 5000;
    let copy = e.clone();
    let running = tokio::spawn(async move { copy.execute(req).await });
    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    assert!(matches!(
        e.execute(request("print(1)")).await,
        Err(EngineError::Busy)
    ));
    assert_eq!(running.await.unwrap().unwrap().verdict, Verdict::Success);
}

// A warm job must use the prestarted path; fallback must not hide failures.
fn warm_request(code: &str) -> ExecuteRequest {
    let mut req = request(code);
    req.memory_mib = 256;
    req.timeout_ms = 10000;
    req
}

async fn warm_engine() -> Engine {
    engine(1, 1).await.with_warm_pool(1).await.unwrap()
}

async fn wait_for_warm(e: &Engine) {
    tokio::time::timeout(std::time::Duration::from_secs(35), async {
        loop {
            if e.stats().await["warm_ready"].as_u64() == Some(1) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("one-shot standby container must be ready");
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn warm_preserves_utf8_and_stdin() {
    use ryu_exec::model::ExecutionMode;
    let e = warm_engine().await;
    let mut req = warm_request("import sys\nprint('日本語: ' + sys.stdin.read(), end='')");
    req.stdin = "é\nhello\n".into();
    let result = e.execute(req).await;
    e.shutdown().await.unwrap();
    let result = result.unwrap();
    assert_eq!(result.execution_mode, ExecutionMode::Warm);
    assert_eq!(result.verdict, Verdict::Success);
    assert_eq!(result.stdout, "日本語: é\nhello\n");
    assert_eq!(result.stderr, "");
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn warm_never_reuses_container_or_files() {
    use ryu_exec::model::ExecutionMode;
    let e = warm_engine().await;
    let first = e
        .execute(warm_request(
            "open('/tmp/sentinel','w').write('first'); print('one')",
        ))
        .await
        .unwrap();
    wait_for_warm(&e).await;
    let second = e
        .execute(warm_request(
            "import os\nassert not os.path.exists('/tmp/sentinel')\nprint('two')",
        ))
        .await
        .unwrap();
    e.shutdown().await.unwrap();
    assert_eq!(first.execution_mode, ExecutionMode::Warm);
    assert_eq!(second.execution_mode, ExecutionMode::Warm);
    assert_eq!(first.verdict, Verdict::Success);
    assert_eq!(second.verdict, Verdict::Success);
    assert_ne!(first.id, second.id);
    for result in [first, second] {
        // Inspect must fail after a job because its container has been removed.
        let status = tokio::process::Command::new("docker")
            .args(["inspect", &format!("ryu-{}", result.id)])
            .output()
            .await
            .unwrap()
            .status;
        assert!(!status.success());
    }
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn custom_memory_uses_cold_path() {
    use ryu_exec::model::ExecutionMode;
    let e = warm_engine().await;
    let result = e.execute(request("print(42)")).await;
    e.shutdown().await.unwrap();
    let result = result.unwrap();
    assert_eq!(result.execution_mode, ExecutionMode::Cold);
    assert_eq!(result.verdict, Verdict::Success);
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn warm_timeout_and_output_limit() {
    use ryu_exec::model::ExecutionMode;
    let e = warm_engine().await;
    let mut req = warm_request("while True: pass");
    req.timeout_ms = 1000;
    let timed = e.execute(req).await.unwrap();
    wait_for_warm(&e).await;
    let flooded = e
        .execute(warm_request("while True: print('x' * 8192)"))
        .await
        .unwrap();
    e.shutdown().await.unwrap();
    assert_eq!(timed.execution_mode, ExecutionMode::Warm);
    assert_eq!(timed.verdict, Verdict::TimeLimitExceeded);
    assert_eq!(flooded.execution_mode, ExecutionMode::Warm);
    assert_eq!(flooded.verdict, Verdict::OutputLimitExceeded);
    assert!(flooded.output_truncated);
    assert!(flooded.stdout.len() <= MAX_OUTPUT_BYTES);
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn warm_keeps_restrictions() {
    use ryu_exec::model::ExecutionMode;
    let e = warm_engine().await;
    let code = "import os, socket\nassert os.getuid()==65534\nassert not os.path.exists('/var/run/docker.sock')\ntry:\n open('/etc/ryu-test','w')\n raise AssertionError('root writable')\nexcept OSError:\n pass\ns=socket.socket(); s.settimeout(1)\ntry:\n s.connect(('192.0.2.1',443))\n raise AssertionError('unexpected network')\nexcept OSError:\n pass\nprint('restricted')";
    let result = e.execute(warm_request(code)).await;
    e.shutdown().await.unwrap();
    let result = result.unwrap();
    assert_eq!(result.execution_mode, ExecutionMode::Warm);
    assert_eq!(result.verdict, Verdict::Success);
    assert_eq!(result.stdout.trim(), "restricted");
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn shutdown_removes_unused_warm_containers() {
    let e = warm_engine().await;
    assert_eq!(e.stats().await["warm_ready"].as_u64(), Some(1));
    e.shutdown().await.unwrap();
    let stats = e.stats().await;
    assert_eq!(stats["warm_ready"].as_u64(), Some(0));
    assert_eq!(stats["warm_preparing"].as_u64(), Some(0));
    assert!(matches!(
        e.execute(warm_request("print(1)")).await,
        Err(EngineError::Busy)
    ));
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn saturated_warm_pool_waits_instead_of_launching_cold_jobs() {
    use ryu_exec::model::ExecutionMode;
    // One standby, two running slots: this deliberately exhausts the pool.
    let e = engine(2, 2).await.with_warm_pool(1).await.unwrap();
    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..2 {
        let copy = e.clone();
        tasks.spawn(async move {
            let mut results = Vec::new();
            for _ in 0..4 {
                results.push(copy.execute(warm_request("print(42)")).await?);
            }
            Ok::<_, EngineError>(results)
        });
    }
    let mut results = Vec::new();
    while let Some(result) = tasks.join_next().await {
        results.extend(result.unwrap().unwrap());
    }
    e.shutdown().await.unwrap();
    assert_eq!(results.len(), 8);
    for result in results {
        assert_eq!(result.verdict, Verdict::Success);
        assert_eq!(result.stdout.trim(), "42");
        assert_eq!(result.execution_mode, ExecutionMode::Warm);
    }
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn selected_control_transport_preserves_exit_codes_and_cleanup() {
    let e = warm_engine().await;
    let expected = std::env::var("RYU_DOCKER_CONTROL").unwrap_or_else(|_| "api".into());
    assert_eq!(
        e.stats().await["docker_control"].as_str(),
        Some(expected.as_str())
    );
    let result = e
        .execute(warm_request(
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(23)",
        ))
        .await;
    e.shutdown().await.unwrap();
    let result = result.unwrap();
    assert_eq!(result.verdict, Verdict::RuntimeError);
    assert_eq!(result.exit_code, Some(23));
    assert_eq!(result.stdout.trim(), "out");
    assert_eq!(result.stderr.trim(), "err");
    assert_eq!(result.execution_mode, ryu_exec::model::ExecutionMode::Warm);
    let status = tokio::process::Command::new("docker")
        .args(["inspect", &format!("ryu-{}", result.id)])
        .output()
        .await
        .unwrap()
        .status;
    assert!(!status.success());
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn standby_capacity_is_independent_from_job_concurrency() {
    use ryu_exec::model::ExecutionMode;
    // Hold three unused containers while permitting just one active job
    // and one queued request. The extra pool entries cannot bypass admission.
    let e = engine(1, 1).await.with_warm_pool(3).await.unwrap();
    let initial = e.stats().await;
    assert_eq!(initial["workers"].as_u64(), Some(1));
    assert_eq!(initial["warm_target"].as_u64(), Some(3));
    assert_eq!(initial["warm_ready"].as_u64(), Some(3));

    let mut jobs = tokio::task::JoinSet::new();
    for _ in 0..2 {
        let copy = e.clone();
        jobs.spawn(async move {
            copy.execute(warm_request("import time; time.sleep(1); print(42)"))
                .await
        });
    }

    let mut saw_queue = false;
    let mut exceeded_limit = false;
    // Poll while both requests run; avoid relying on a fixed startup delay.
    let observed = tokio::time::timeout(std::time::Duration::from_secs(15), async {
        while !jobs.is_empty() {
            let stats = e.stats().await;
            exceeded_limit |= stats["running"].as_u64().unwrap_or(u64::MAX) > 1;
            saw_queue |= stats["queued"].as_u64() == Some(1);
            if saw_queue {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await;
    let mut results = Vec::new();
    while let Some(result) = jobs.join_next().await {
        results.push(result);
    }
    e.shutdown().await.unwrap();
    assert!(observed.is_ok() && saw_queue);
    assert!(!exceeded_limit);
    assert_eq!(results.len(), 2);
    let mut max_queue_ms = 0;
    for result in results {
        let result = result.unwrap().unwrap();
        assert_eq!(result.execution_mode, ExecutionMode::Warm);
        assert_eq!(result.verdict, Verdict::Success);
        assert_eq!(result.stdout.trim(), "42");
        max_queue_ms = max_queue_ms.max(result.queue_ms);
    }
    assert!(max_queue_ms > 0);
    assert_eq!(e.stats().await["warm_ready"].as_u64(), Some(0));
    assert_eq!(e.stats().await["warm_preparing"].as_u64(), Some(0));
}


#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn health_rechecks_and_rejects_missing_image() {
    let e = engine(1, 0).await;
    for _ in 0..3 {
        e.check_runtime().await.unwrap();
    }
    let missing = Engine::new("ryu-test-missing-image:never-pull".into(), 1, 0).unwrap();
    assert!(missing.check_runtime().await.is_err());
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn bounded_refill_preserves_warm_isolation_and_shutdown() {
    use ryu_exec::model::ExecutionMode;
    use std::collections::HashSet;
    let e = engine(2, 2)
        .await
        .with_refill_limit(1)
        .unwrap()
        .with_warm_pool(3)
        .await
        .unwrap();
    let initial = e.stats().await;
    assert_eq!(initial["warm_ready"].as_u64(), Some(3));
    assert_eq!(initial["warm_refill"]["limit"].as_u64(), Some(1));
    assert_eq!(initial["warm_refill"]["completed"].as_u64(), Some(3));
    let mut jobs = tokio::task::JoinSet::new();
    for _ in 0..2 {
        let e = e.clone();
        jobs.spawn(async move {
            let mut results = Vec::new();
            for _ in 0..3 {
                results.push(e.execute(warm_request(
                    "import os; assert not os.path.exists('/tmp/ryu-refill'); open('/tmp/ryu-refill','w').close(); print(42)"
                )).await?);
            }
            Ok::<_, EngineError>(results)
        });
    }
    let mut all = Vec::new();
    while let Some(result) = jobs.join_next().await {
        all.extend(result.unwrap().unwrap());
    }
    e.shutdown().await.unwrap();
    let final_stats = e.stats().await;
    assert_eq!(final_stats["warm_ready"].as_u64(), Some(0));
    assert_eq!(final_stats["warm_preparing"].as_u64(), Some(0));
    assert_eq!(final_stats["warm_refill"]["active"].as_u64(), Some(0));
    assert_eq!(final_stats["warm_refill"]["failed"].as_u64(), Some(0));
    assert_eq!(all.len(), 6);
    let mut ids = HashSet::new();
    for result in all {
        assert_eq!(result.verdict, Verdict::Success);
        assert_eq!(result.execution_mode, ExecutionMode::Warm);
        assert_eq!(result.stdout.trim(), "42");
        assert!(ids.insert(result.id));
    }
}
