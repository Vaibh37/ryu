//! Bounded payload regression tests for the v0.7.1 transport.
use axum::{body::Body, http::{Request, StatusCode}};
use ryu_exec::{
    api::{router, ApiToken},
    engine::Engine,
    model::{ExecuteRequest, ExecutionMode, Verdict, MAX_STDIN_BYTES},
};
use serde_json::json;
use tower::ServiceExt;

const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn request(code: &str, stdin: String, timeout_ms: u64) -> ExecuteRequest {
    ExecuteRequest { code: code.into(), stdin, timeout_ms, memory_mib: 256 }
}

#[test]
fn exact_utf8_and_overflow_limits() {
    assert_eq!(MAX_STDIN_BYTES, 128 * 1024);
    let mut req = request("pass", "é".repeat(MAX_STDIN_BYTES / 2), 8000);
    assert_eq!(req.stdin.len(), MAX_STDIN_BYTES);
    assert!(req.validate().is_ok());
    req.stdin.push('x');
    assert!(req.validate().is_err());
}

async fn status(body: String, authorized: bool) -> StatusCode {
    let engine = Engine::new("python:3.11-slim".into(), 1, 0).unwrap();
    let app = router(engine, ApiToken::parse(TOKEN).unwrap());
    let mut builder = Request::post("/v1/execute").header("content-type", "application/json");
    if authorized {
        builder = builder.header("authorization", format!("Bearer {TOKEN}"));
    }
    app.oneshot(builder.body(Body::from(body)).unwrap()).await.unwrap().status()
}

#[tokio::test]
async fn large_payload_rejections_stay_bounded_and_authenticated() {
    // Invalid timeout makes this a pre-Docker validation test.
    let valid_size = json!({"code":"pass","stdin":"é".repeat(MAX_STDIN_BYTES / 2),
                            "timeout_ms":0}).to_string();
    assert_eq!(status(valid_size, true).await, StatusCode::UNPROCESSABLE_ENTITY);
    let oversized = json!({"code":"pass","stdin":"a".repeat(MAX_STDIN_BYTES + 1),
                           "timeout_ms":8000}).to_string();
    assert_eq!(status(oversized, true).await, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(status(" ".repeat(512 * 1024 + 1), true).await, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(status(" ".repeat(512 * 1024 + 1), false).await, StatusCode::UNAUTHORIZED);
}

async fn local_engine() -> Engine {
    let image = std::env::var("RYU_IMAGE").unwrap_or_else(|_| "python:3.11-slim".into());
    let e = Engine::new(image, 1, 0).unwrap();
    e.check_runtime().await.unwrap();
    e
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn maximum_utf8_payload_survives_warm_and_cold_transport() {
    let engine = local_engine().await.with_warm_pool(1).await.unwrap();
    let code = "import sys\ns=sys.stdin.read()\nassert s=='é'*65536\nprint(len(s.encode('utf-8')))";
    let input = "é".repeat(MAX_STDIN_BYTES / 2);
    let warm = engine.execute(request(code, input.clone(), 10000)).await;
    let mut cold = request(code, input, 10000);
    cold.memory_mib = 128;
    let cold = engine.execute(cold).await;
    engine.shutdown().await.unwrap();
    for (result, expected) in [(warm.unwrap(), ExecutionMode::Warm), (cold.unwrap(), ExecutionMode::Cold)] {
        assert_eq!(result.verdict, Verdict::Success);
        assert_eq!(result.execution_mode, expected);
        assert_eq!(result.stdout.trim(), "131072");
    }
}

#[tokio::test]
#[ignore = "requires Linux Docker"]
async fn blocked_large_stdin_writer_is_cancelled_and_worker_recovers() {
    let engine = local_engine().await.with_warm_pool(1).await.unwrap();
    let timed = engine.execute(request("while True: pass", "x".repeat(MAX_STDIN_BYTES), 1000)).await;
    let after = engine.execute(request("print(42)", String::new(), 10000)).await;
    engine.shutdown().await.unwrap();
    assert_eq!(timed.unwrap().verdict, Verdict::TimeLimitExceeded);
    let after = after.unwrap();
    assert_eq!(after.verdict, Verdict::Success);
    assert_eq!(after.stdout.trim(), "42");
}
