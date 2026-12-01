//! Opt-in Docker suite for the shared multi-runtime scheduler and API routes.
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use ryu_exec::{
    api,
    engine::{MultiConfig, MultiEngine},
    model::{EngineError, ExecuteRequest, ExecutionMode, ExecutionResult, Verdict},
};
use std::time::Duration;
use tower::ServiceExt;

fn req(code: &str, memory_mib: u32) -> ExecuteRequest {
    ExecuteRequest {
        code: code.into(),
        stdin: String::new(),
        timeout_ms: 15000,
        memory_mib,
    }
}

#[tokio::test]
#[ignore = "requires local Linux Docker and the existing ML image"]
async fn routes_isolate_state_and_share_admission() {
    let ml = std::env::var("RYU_MULTI_ML_IMAGE").unwrap_or_else(|_| "ryu-ml:0.4.0".into());
    let multi = MultiEngine::start(MultiConfig {
        python_image: std::env::var("RYU_MULTI_PYTHON_IMAGE")
            .unwrap_or_else(|_| "python:3.11-slim".into()),
        numpy_image: std::env::var("RYU_MULTI_NUMPY_IMAGE").unwrap_or_else(|_| ml.clone()),
        torch_image: ml,
        workers: 1,
        queue: 1,
        python_pool: 1,
        numpy_pool: 1,
        torch_pool: 1,
    })
    .await
    .unwrap();
    let credential = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let auth = format!("Bearer {credential}");
    let app = api::multi_router(multi.clone(), api::ApiToken::parse(credential).unwrap());
    let unauthorized = app
        .clone()
        .oneshot(
            Request::post("/v1/execute/torch")
                .body(Body::from("invalid json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), 401);
    let py = multi.execute("python",req(
        "import sys; assert 'numpy' not in sys.modules and 'torch' not in sys.modules; print(42)",256)).await;
    let np = multi.execute("numpy",req(
        "import sys; assert 'numpy' in sys.modules and 'torch' not in sys.modules; import numpy as np; np.ryu_marker=True; open('/tmp/ryu-multi','w').write('x'); print(float(np.dot([1,2],[3,4])))",512)).await;
    let np_next = multi.execute("numpy",req(
        "import sys,os,numpy as np; assert 'torch' not in sys.modules; assert not hasattr(np,'ryu_marker'); assert not os.path.exists('/tmp/ryu-multi'); print('fresh')",512)).await;
    let torch = app.clone().oneshot(Request::post("/v1/execute/torch")
        .header("content-type","application/json").header("authorization",auth.clone())
        .body(Body::from(r#"{"code":"import sys; assert 'numpy' in sys.modules and 'torch' in sys.modules; import torch; print(torch.tensor([1,2,3]).sum().item())","memory_mib":1024,"timeout_ms":15000}"#)).unwrap()).await;
    let unknown = app
        .clone()
        .oneshot(
            Request::post("/v1/execute/unknown")
                .header("content-type", "application/json")
                .header("authorization", auth.clone())
                .body(Body::from(r#"{"code":"pass"}"#))
                .unwrap(),
        )
        .await;
    let too_large = multi.execute("numpy", req("pass", 2048)).await;

    // Two distinct lanes contend for a single active permit. The queued
    // request must not run and another admission must be rejected.
    let running = {
        let m = multi.clone();
        tokio::spawn(async move {
            m.execute("python", req("import time; time.sleep(2); print(42)", 256))
                .await
        })
    };
    let entered = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if multi.stats().await["running"].as_u64() == Some(1) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let queued = {
        let m = multi.clone();
        tokio::spawn(async move { m.execute("numpy", req("print(43)", 512)).await })
    };
    let saw_queue = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let stats = multi.stats().await;
            if stats["running"].as_u64() == Some(1) && stats["queued"].as_u64() == Some(1) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let excess = if saw_queue.is_ok() {
        Some(multi.execute("torch", req("pass", 1024)).await)
    } else {
        None
    };
    let a = running.await;
    let b = queued.await;
    multi.shutdown().await.unwrap();

    for (result, runtime, preloaded, stdout) in [
        (py, "python", false, "42"),
        (np, "numpy", true, "11.0"),
        (np_next, "numpy", true, "fresh"),
    ] {
        let r = result.unwrap();
        assert_eq!(r.verdict, Verdict::Success, "{}", r.stderr);
        assert_eq!(r.runtime, runtime);
        assert_eq!(r.execution_mode, ExecutionMode::Warm);
        assert_eq!(r.ml_preloaded, preloaded);
        assert_eq!(r.stdout.trim(), stdout);
    }
    let response = torch.unwrap();
    assert_eq!(response.status(), 200);
    let body = to_bytes(response.into_body(), 512 * 1024).await.unwrap();
    let r: ExecutionResult = serde_json::from_slice(&body).unwrap();
    assert_eq!(r.runtime, "torch");
    assert!(r.ml_preloaded);
    assert_eq!(r.verdict, Verdict::Success, "{}", r.stderr);
    assert_eq!(r.stdout.trim(), "6");
    assert_eq!(unknown.unwrap().status(), 422);
    assert!(matches!(too_large, Err(EngineError::Invalid(_))));
    assert!(entered.is_ok() && saw_queue.is_ok());
    assert!(matches!(excess, Some(Err(EngineError::Busy))));
    assert_eq!(a.unwrap().unwrap().verdict, Verdict::Success);
    let b = b.unwrap().unwrap();
    assert_eq!(b.verdict, Verdict::Success);
    assert!(b.queue_ms > 0);
    let stats = multi.stats().await;
    for name in ["python", "numpy", "torch"] {
        assert_eq!(stats["pools"][name]["warm_ready"].as_u64(), Some(0));
        assert_eq!(stats["pools"][name]["warm_preparing"].as_u64(), Some(0));
    }
}
