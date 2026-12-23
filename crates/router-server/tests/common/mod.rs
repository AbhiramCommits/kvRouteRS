//! A stand-in worker that answers in vLLM's response format, plus a router
//! wired to it over real sockets.

use std::net::SocketAddr;
use std::time::Duration;

use axum::body::Body;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use router_core::RouterConfig;
use router_server::state::AppState;
use serde_json::{json, Value};

pub const KNOWN_MODEL: &str = "test-model";
pub const CHUNK_DELAY: Duration = Duration::from_millis(50);

/// Owns its own runtime, so dropping it closes every open connection at once,
/// the way a killed process does.
pub struct FakeWorker {
    pub addr: SocketAddr,
    runtime: Option<tokio::runtime::Runtime>,
}

impl FakeWorker {
    pub fn start(addr: SocketAddr) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("worker runtime");
        let socket = std::net::TcpListener::bind(addr).expect("bind worker");
        socket.set_nonblocking(true).expect("nonblocking");
        let addr = socket.local_addr().expect("worker address");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(socket).expect("listener");
            let app = Router::new()
                .route("/health", get(|| async { "" }))
                .route("/v1/chat/completions", post(complete));
            axum::serve(listener, app).await.expect("serve worker");
        });
        Self {
            addr,
            runtime: Some(runtime),
        }
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for FakeWorker {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

async fn complete(Json(body): Json<Value>) -> Response {
    if body["model"] != KNOWN_MODEL {
        let error = json!({"error": {"message": "The model does not exist.", "code": 404}});
        return (StatusCode::NOT_FOUND, Json(error)).into_response();
    }
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(4);
    if body["stream"] != true {
        return Json(json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": max_tokens},
        }))
        .into_response();
    }
    let events = stream::unfold(0, move |sent| async move {
        if sent > max_tokens {
            return None;
        }
        let content = if sent == 0 { "" } else { "word " };
        if sent > 0 {
            tokio::time::sleep(CHUNK_DELAY).await;
        }
        let event = json!({"choices": [{"index": 0, "delta": {"content": content}}]});
        let mut text = format!("data: {event}\n\n");
        if sent == max_tokens {
            text.push_str("data: [DONE]\n\n");
        }
        Some((Ok::<_, std::io::Error>(text), sent + 1))
    });
    Response::new(Body::from_stream(events))
}

/// Start a cache-aware router over `workers`. The metrics recorder is global,
/// so each test binary may call this once.
pub async fn start_router(workers: &[&FakeWorker]) -> (AppState, String) {
    let mut yaml =
        "routing_policy: cache_aware\nhealth_check_interval_secs: 1\nworkers:\n".to_string();
    for worker in workers {
        yaml.push_str(&format!("  - url: {}\n    pool: both\n", worker.url()));
    }
    let config = RouterConfig::from_yaml(&yaml).expect("router config");
    let state = AppState::new(config).expect("router state");
    router_server::health::spawn_health_poller(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind router");
    let url = format!("http://{}", listener.local_addr().expect("router address"));
    let app = router_server::api::build_router(state.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.expect("serve router") });
    wait_until("every worker is healthy", || {
        state.registry.healthy_count() == workers.len()
    })
    .await;
    (state, url)
}

pub async fn wait_until(what: &str, condition: impl Fn() -> bool) {
    for _ in 0..200 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting until {what}");
}

pub async fn send(
    router: &str,
    model: &str,
    prompt: &str,
    stream: bool,
    max_tokens: u64,
) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{router}/v1/chat/completions"))
        .json(&json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": stream,
        }))
        .send()
        .await
        .expect("router reachable")
}
