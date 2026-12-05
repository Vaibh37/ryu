use crate::{
    engine::{Engine, MultiEngine},
    model::{EngineError, ExecuteRequest},
};
use axum::{extract::FromRequest, Extension};
use axum::{
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use std::{sync::{Arc, Mutex}, time::{Duration, Instant}};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;

/// Limit concurrent execution-body reads before engine admission. All runtime
/// routes on the same router share this gate. This is not a TCP connection limit.
const MAX_BODY_READS: usize = 8;
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone)]
struct Ingress {
    slots: Arc<Semaphore>,
    body_timeout: Duration,
}

impl Ingress {
    fn new() -> Self {
        Self {
            slots: Arc::new(Semaphore::new(MAX_BODY_READS)),
            body_timeout: BODY_READ_TIMEOUT,
        }
    }
}

/// Authentication runs in the outer route middleware. Only an authenticated
/// execute handler reaches this extractor; stats and health do not reserve slots.
struct BoundedJson(ExecuteRequest);

impl<S: Send + Sync> FromRequest<S> for BoundedJson {
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let ingress = request
            .extensions()
            .get::<Ingress>()
            .cloned()
            .ok_or_else(|| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error": "execution ingress unavailable"})),
                )
                    .into_response()
            })?;
        let _permit = ingress.slots.try_acquire_owned().map_err(|_| {
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({"error": "execution ingress is full"})),
            )
                .into_response()
        })?;
        // The existing DefaultBodyLimit is retained by Json::from_request.
        // Do not apply this deadline to queued or running executions.
        match tokio::time::timeout(
            ingress.body_timeout,
            Json::<ExecuteRequest>::from_request(request, state),
        )
        .await
        {
            Ok(Ok(Json(value))) => Ok(Self(value)),
            Ok(Err(rejection)) => Err(rejection.into_response()),
            Err(_) => Err((
                StatusCode::REQUEST_TIMEOUT,
                Json(json!({"error": "execution request body deadline expired"})),
            )
                .into_response()),
        }
        // The permit drops on every exit, including cancellation. The engine
        // independently bounds admitted jobs and owns their cleanup.
    }
}

/// A 256-bit service credential encoded as 64 lowercase hexadecimal digits.
/// No Debug implementation; never return or log the secret.
#[derive(Clone)]
pub struct ApiToken([u8; 64]);

impl ApiToken {
    pub fn parse(value: &str) -> Result<Self, &'static str> {
        let bytes = value.as_bytes();
        if bytes.len() != 64
            || !bytes
                .iter()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
        {
            return Err("RYU_API_TOKEN must be 64 lowercase hex characters (generate with secrets.token_hex(32))");
        }
        let mut token = [0u8; 64];
        token.copy_from_slice(bytes);
        Ok(Self(token))
    }

    fn accepts(&self, headers: &HeaderMap) -> bool {
        let all = headers.get_all(header::AUTHORIZATION);
        let mut values = all.iter();
        let Some(value) = values.next() else {
            return false;
        };
        if values.next().is_some() {
            return false;
        }
        let Some(candidate) = value.as_bytes().strip_prefix(b"Bearer ") else {
            return false;
        };
        let Ok(candidate) = <&[u8; 64]>::try_from(candidate) else {
            return false;
        };
        bool::from(self.0.as_slice().ct_eq(candidate.as_slice()))
    }
}

// Process-wide authenticated request budget shared by router clones.
struct RateBucket {
    capacity: f64,
    tokens: f64,
    refill_per_second: f64,
    updated: Instant,
}

impl RateBucket {
    fn new(capacity: f64, refill_per_second: f64, now: Instant) -> Self {
        Self {
            capacity,
            tokens: capacity,
            refill_per_second,
            updated: now,
        }
    }

    fn take(&mut self, now: Instant) -> bool {
        let elapsed = now.saturating_duration_since(self.updated).as_secs_f64();
        self.updated = now;
        self.tokens = (self.tokens + elapsed * self.refill_per_second)
            .min(self.capacity);

        if self.tokens < 1.0 {
            return false;
        }

        self.tokens -= 1.0;
        true
    }
}

struct AuthGate {
    token: ApiToken,
    requests: Mutex<RateBucket>,
    health: Mutex<RateBucket>,
    health_slots: Arc<Semaphore>,
}

impl AuthGate {
    fn new(token: ApiToken) -> Self {
        let now = Instant::now();

        Self {
            token,
            requests: Mutex::new(RateBucket::new(32.0, 16.0, now)),
            health: Mutex::new(RateBucket::new(2.0, 2.0, now)),
            health_slots: Arc::new(Semaphore::new(1)),
        }
    }

    fn allow(bucket: &Mutex<RateBucket>) -> bool {
        bucket.lock()
            .map(|mut state| state.take(Instant::now()))
            .unwrap_or(false)
    }
}

fn rate_limited(message: &'static str) -> Response {
    (
        StatusCode::TOO_MANY_REQUESTS,
        [(header::RETRY_AFTER, "1")],
        Json(json!({"error": message})),
    ).into_response()
}

async fn require_token(
    State(gate): State<Arc<AuthGate>>,
    request: Request,
    next: Next,
) -> Response {
    if !gate.token.accepts(request.headers()) {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
            Json(json!({"error":"authorization required"})),
        )
            .into_response();
    }
    if !AuthGate::allow(&gate.requests) {
        return rate_limited("request rate limit exceeded");
    }

    let _health_permit = if request.uri().path() == "/health" {
        let permit = match gate.health_slots.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => return rate_limited("health check already running"),
        };

        if !AuthGate::allow(&gate.health) {
            return rate_limited("health check rate limit exceeded");
        }

        Some(permit)
    } else {
        None
    };

    next.run(request).await
}

pub fn router(engine: Engine, token: ApiToken) -> Router {
    router_with_ingress(engine, token, Ingress::new())
}

fn router_with_ingress(engine: Engine, token: ApiToken, ingress: Ingress) -> Router {
    router_with_gate(engine, ingress, Arc::new(AuthGate::new(token)))
}

fn router_with_gate(engine: Engine, ingress: Ingress, gate: Arc<AuthGate>) -> Router {
    Router::new()
        .route("/v1/stats", get(stats))
        .route("/v1/execute", post(execute))
        .route("/health", get(health))
        .route_layer(middleware::from_fn_with_state(gate, require_token))
        .layer(Extension(ingress))
        .layer(DefaultBodyLimit::max(512 * 1024))
        .with_state(engine)
}

pub fn multi_router(engine: MultiEngine, token: ApiToken) -> Router {
    Router::new()
        .route("/v1/stats", get(multi_stats))
        .route("/v1/execute", post(multi_default))
        .route("/v1/execute/{runtime}", post(multi_execute))
        .route("/health", get(multi_health))
        .route_layer(middleware::from_fn_with_state(Arc::new(AuthGate::new(token)), require_token))
        .layer(Extension(Ingress::new()))
        .layer(DefaultBodyLimit::max(512 * 1024))
        .with_state(engine)
}


#[cfg(target_os = "linux")]
pub fn checkpoint_router(engine: crate::checkpoint::CheckpointEngine, token: ApiToken) -> Router {
    Router::new()
        .route("/v1/stats", get(checkpoint_stats))
        .route("/v1/execute", post(checkpoint_execute))
        .route("/v1/execute/torch", post(checkpoint_execute))
        .route("/health", get(checkpoint_health))
        .route_layer(middleware::from_fn_with_state(Arc::new(AuthGate::new(token)), require_token))
        .layer(Extension(Ingress::new()))
        .layer(DefaultBodyLimit::max(512 * 1024))
        .with_state(engine)
}

#[cfg(target_os = "linux")]
async fn checkpoint_health(State(engine): State<crate::checkpoint::CheckpointEngine>) -> Response {
    match engine.check_runtime().await {
        Ok(()) => (StatusCode::OK, Json(json!({"status":"ok","version":env!("CARGO_PKG_VERSION"),"backend":"checkpoint"}))).into_response(),
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status":"unavailable"}))).into_response(),
    }
}
#[cfg(target_os = "linux")]
async fn checkpoint_stats(State(engine): State<crate::checkpoint::CheckpointEngine>) -> Json<serde_json::Value> {
    Json(engine.stats().await)
}
#[cfg(target_os = "linux")]
async fn checkpoint_execute(State(engine): State<crate::checkpoint::CheckpointEngine>, BoundedJson(request): BoundedJson) -> Response {
    execute_response(engine.execute(request).await)
}

async fn multi_health(State(engine): State<MultiEngine>) -> Response {
    match engine.check_runtime().await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unavailable"})),
        )
            .into_response(),
    }
}

async fn multi_stats(State(engine): State<MultiEngine>) -> Json<serde_json::Value> {
    Json(engine.stats().await)
}

async fn multi_default(
    State(engine): State<MultiEngine>,
    BoundedJson(request): BoundedJson,
) -> Response {
    execute_response(engine.execute("python", request).await)
}

async fn multi_execute(
    State(engine): State<MultiEngine>,
    Path(runtime): Path<String>,
    BoundedJson(request): BoundedJson,
) -> Response {
    execute_response(engine.execute(&runtime, request).await)
}

async fn health(State(engine): State<Engine>) -> Response {
    match engine.check_runtime().await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unavailable"})),
        )
            .into_response(),
    }
}

async fn stats(State(engine): State<Engine>) -> Json<serde_json::Value> {
    Json(engine.stats().await)
}

async fn execute(State(engine): State<Engine>, BoundedJson(request): BoundedJson) -> Response {
    execute_response(engine.execute(request).await)
}

fn execute_response(result: Result<crate::model::ExecutionResult, EngineError>) -> Response {
    match result {
        Ok(result) => Json(result).into_response(),
        Err(error) => {
            let status = match &error {
                EngineError::Invalid(_) => StatusCode::UNPROCESSABLE_ENTITY,
                EngineError::Busy => StatusCode::TOO_MANY_REQUESTS,
                EngineError::QueueTimeout => StatusCode::SERVICE_UNAVAILABLE,
                EngineError::Infrastructure => StatusCode::SERVICE_UNAVAILABLE,
            };
            (status, Json(json!({"error": error.to_string()}))).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;
    const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    fn token() -> ApiToken {
        ApiToken::parse(TOKEN).unwrap()
    }
    fn authorization() -> String {
        format!("Bearer {TOKEN}")
    }

    #[test]
    fn rate_bucket_refills_and_caps() {
        let start = Instant::now();
        let mut bucket = RateBucket::new(2.0, 2.0, start);

        assert!(bucket.take(start));
        assert!(bucket.take(start));
        assert!(!bucket.take(start));
        assert!(!bucket.take(start + Duration::from_millis(250)));
        assert!(bucket.take(start + Duration::from_millis(500)));
        assert!(!bucket.take(start + Duration::from_millis(500)));

        let later = start + Duration::from_secs(60);
        assert!(bucket.take(later));
        assert!(bucket.take(later));
        assert!(!bucket.take(later));
    }

    #[tokio::test]
    async fn authenticated_rate_limit_is_shared_across_routes() {
        let gate = Arc::new(AuthGate::new(token()));
        *gate.requests.lock().unwrap() =
            RateBucket::new(1.0, 0.0, Instant::now());

        let app = router_with_gate(
            Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
            Ingress::new(),
            gate,
        );

        let unauthorized = app.clone().oneshot(
            Request::get("/health").body(Body::empty()).unwrap()
        ).await.unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        let stats = app.clone().oneshot(
            Request::get("/v1/stats")
                .header("authorization", authorization())
                .body(Body::empty()).unwrap()
        ).await.unwrap();
        assert_eq!(stats.status(), StatusCode::OK);

        let limited = app.oneshot(
            Request::post("/v1/execute")
                .header("authorization", authorization())
                .header("content-type", "application/json")
                .body(Body::from("malformed JSON")).unwrap()
        ).await.unwrap();

        assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(limited.headers()[header::RETRY_AFTER], "1");
    }

    #[tokio::test]
    async fn health_concurrency_is_bounded_before_docker() {
        let gate = Arc::new(AuthGate::new(token()));
        let held = gate.health_slots.clone().try_acquire_owned().unwrap();

        let app = router_with_gate(
            Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
            Ingress::new(),
            gate,
        );

        let health = app.clone().oneshot(
            Request::get("/health")
                .header("authorization", authorization())
                .body(Body::empty()).unwrap()
        ).await.unwrap();

        assert_eq!(health.status(), StatusCode::TOO_MANY_REQUESTS);

        let stats = app.oneshot(
            Request::get("/v1/stats")
                .header("authorization", authorization())
                .body(Body::empty()).unwrap()
        ).await.unwrap();

        assert_eq!(stats.status(), StatusCode::OK);
        drop(held);
    }

    #[test]
    fn token_format_and_comparison() {
        assert!(ApiToken::parse("short").is_err());
        assert!(ApiToken::parse(&"G".repeat(64)).is_err());
        let mut headers = HeaderMap::new();
        assert!(!token().accepts(&headers));
        headers.insert(header::AUTHORIZATION, authorization().parse().unwrap());
        assert!(token().accepts(&headers));
        headers.append(header::AUTHORIZATION, authorization().parse().unwrap());
        assert!(!token().accepts(&headers));
    }

    #[tokio::test]
    async fn authorization_precedes_body_and_docker() {
        for path in ["/v1/execute", "/v1/stats", "/health"] {
            for auth in [None, Some("Bearer wrong"), Some("Basic abc")] {
                let app = router(
                    Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
                    token(),
                );
                let mut req = if path == "/v1/execute" {
                    Request::post(path)
                } else {
                    Request::get(path)
                };
                if let Some(value) = auth {
                    req = req.header("authorization", value);
                }
                let response = app
                    .oneshot(req.body(Body::from("malformed JSON")).unwrap())
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            }
        }
    }

    #[tokio::test]
    async fn invalid_request_is_rejected_before_docker() {
        let app = router(
            Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
            token(),
        );
        let response = app
            .oneshot(
                Request::post("/v1/execute")
                    .header("content-type", "application/json")
                    .header("authorization", authorization())
                    .body(Body::from(r#"{"code":"pass","timeout_ms":999999}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn memory_limit_and_client_profile_are_rejected_before_docker() {
        for body in [
            r#"{"code":"pass","memory_mib":1024}"#,
            r#"{"code":"pass","runtime_profile":"ml"}"#,
        ] {
            let app = router(
                Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
                token(),
            );
            let response = app
                .oneshot(
                    Request::post("/v1/execute")
                        .header("content-type", "application/json")
                        .header("authorization", authorization())
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        }
    }

    #[tokio::test]
    async fn ml_memory_limit_is_enforced_before_docker() {
        let app = router(
            Engine::new_for_profile(
                "ryu-ml:0.4.0".into(),
                1,
                0,
                crate::model::RuntimeProfile::Ml,
            )
            .unwrap(),
            token(),
        );
        let response = app
            .oneshot(
                Request::post("/v1/execute")
                    .header("content-type", "application/json")
                    .header("authorization", authorization())
                    .body(Body::from(r#"{"code":"pass","memory_mib":2049}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn body_limit_applies() {
        let app = router(
            Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
            token(),
        );
        let response = app
            .oneshot(
                Request::post("/v1/execute")
                    .header("content-type", "application/json")
                    .header("authorization", authorization())
                    .body(Body::from(vec![b' '; 512 * 1024 + 1]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn ingress_saturation_preserves_auth_stats_and_recovery() {
        let ingress = Ingress::new();
        let held = ingress
            .slots
            .clone()
            .try_acquire_many_owned(MAX_BODY_READS as u32)
            .unwrap();
        let app = router_with_ingress(
            Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
            token(),
            ingress.clone(),
        );
        let request = |auth: bool| {
            let mut req = Request::post("/v1/execute").header("content-type", "application/json");
            if auth {
                req = req.header("authorization", authorization());
            }
            req.body(Body::from(r#"{"code":"pass","timeout_ms":999999}"#))
                .unwrap()
        };
        assert_eq!(
            app.clone().oneshot(request(false)).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            app.clone().oneshot(request(true)).await.unwrap().status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        let stats = app
            .clone()
            .oneshot(
                Request::get("/v1/stats")
                    .header("authorization", authorization())
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stats.status(), StatusCode::OK);
        drop(held);
        assert_eq!(
            app.oneshot(request(true)).await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(ingress.slots.available_permits(), MAX_BODY_READS);
    }

    #[tokio::test]
    async fn stalled_body_times_out_and_releases_ingress() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let ingress = Ingress {
            slots: Arc::new(Semaphore::new(1)),
            body_timeout: Duration::from_millis(100),
        };
        let app = router_with_ingress(
            Engine::new("python:3.11-slim".into(), 1, 0).unwrap(),
            token(),
            ingress.clone(),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_app = app.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, server_app).await.unwrap();
        });
        let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
        socket.write_all(format!("POST /v1/execute HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAuthorization: {}\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{{", authorization()).as_bytes()).await.unwrap();
        let mut line = String::new();
        let mut reader = BufReader::new(socket);
        tokio::time::timeout(Duration::from_secs(3), reader.read_line(&mut line))
            .await
            .unwrap()
            .unwrap();
        assert!(
            line.starts_with("HTTP/1.1 408 "),
            "unexpected status: {line}"
        );
        assert_eq!(ingress.slots.available_permits(), 1);
        let response = app
            .oneshot(
                Request::post("/v1/execute")
                    .header("authorization", authorization())
                    .header("content-type", "application/json")
                    .body(Body::from("malformed JSON"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(ingress.slots.available_permits(), 1);
        server.abort();
    }
}
