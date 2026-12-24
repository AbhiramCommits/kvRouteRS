use std::io;
use std::pin::Pin;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{unfold, Stream, StreamExt};
use futures_util::TryStreamExt;
use router_core::{
    chain_hash, ChatCompletionRequest, InflightGuard, Pool, RouterError, RoutingPolicy, Worker,
};
use serde_json::{json, Value};
use tracing::{error, info, info_span, warn, Instrument};

use crate::{completion::CompletionMeter, metrics, state::AppState};

/// Errors surfaced over HTTP. Maps onto OpenAI-style `{"error": {...}}` bodies.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    error_type: String,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            error_type: error_type.into(),
            message: message.into(),
        }
    }

    fn upstream(worker: &Worker, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("worker {} failed: {}", worker.url, message.into()),
        )
    }

    fn no_healthy_workers() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_healthy_workers",
            "no healthy workers are currently available",
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(json!({
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.status.as_u16(),
            }
        }));
        (self.status, body).into_response()
    }
}

impl From<RouterError> for ApiError {
    fn from(error: RouterError) -> Self {
        match error {
            RouterError::NoHealthyWorkers { .. } | RouterError::NoHealthyWorkersInPool { .. } => {
                ApiError::no_healthy_workers()
            }
            RouterError::KvTransfer { reason, .. } => {
                ApiError::new(StatusCode::BAD_GATEWAY, "kv_transfer_error", reason)
            }
            RouterError::PolicyNotImplemented(policy) => ApiError::new(
                StatusCode::NOT_IMPLEMENTED,
                "unimplemented",
                format!("routing policy `{policy}` is not implemented yet"),
            ),
            RouterError::DisaggregatedRequiresTwoPhase => ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid_routing_mode",
                "disaggregated policy requires two-phase routing; this endpoint used single-phase",
            ),
            RouterError::Config(message) => {
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "config_error", message)
            }
        }
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        ApiError::new(rejection.status(), "invalid_request", rejection.body_text())
    }
}

/// Bookkeeping needed to emit one structured log record per proxied request,
/// including streaming requests whose body finishes after the handler returns.
struct RequestTelemetry {
    request_id: String,
    worker: Worker,
    policy: RoutingPolicy,
    matched_prefix_blocks: usize,
    prompt_blocks: usize,
    score: f64,
    started: Instant,
    /// Held until the response body is fully drained (or the request fails),
    /// releasing the worker's in-flight count exactly once via `Drop`. Never
    /// read directly — its lifetime is the point.
    _guard: InflightGuard,
    details: CompletionDetails,
}

#[derive(Debug)]
enum CompletionDetails {
    Single,
    Disaggregated {
        prefill_worker: String,
        prefill_ms: u64,
        kv_transfer_ms: u64,
    },
}

impl RequestTelemetry {
    fn finish(
        &self,
        ttft: Duration,
        total: Duration,
        upstream_prefix_hit: Option<&str>,
        tokens: u64,
    ) {
        match &self.details {
            CompletionDetails::Single => info!(
                request_id = %self.request_id,
                worker = %self.worker.url,
                pool = %self.worker.pool,
                policy = %self.policy,
                matched_prefix_blocks = self.matched_prefix_blocks,
                prompt_blocks = self.prompt_blocks,
                score = self.score,
                tokens = tokens,
                upstream_prefix_hit = upstream_prefix_hit.unwrap_or("n/a"),
                ttft_ms = ttft.as_millis() as u64,
                total_latency_ms = total.as_millis() as u64,
                "chat completion served"
            ),
            CompletionDetails::Disaggregated {
                prefill_worker,
                prefill_ms,
                kv_transfer_ms,
            } => info!(
                request_id = %self.request_id,
                prefill_worker = %prefill_worker,
                decode_worker = %self.worker.url,
                pool = %self.worker.pool,
                policy = %self.policy,
                matched_prefix_blocks = self.matched_prefix_blocks,
                prompt_blocks = self.prompt_blocks,
                score = self.score,
                tokens = tokens,
                prefill_ms,
                kv_transfer_ms,
                upstream_prefix_hit = upstream_prefix_hit.unwrap_or("n/a"),
                ttft_ms = ttft.as_millis() as u64,
                total_latency_ms = total.as_millis() as u64,
                "chat completion served (disaggregated)"
            ),
        }
        metrics::record_request(&self.worker.url, self.policy, 200);
        metrics::record_cache_hit_blocks(self.matched_prefix_blocks as u64);
        metrics::record_prompt_blocks(self.prompt_blocks as u64);
        metrics::record_hit_stats(
            &self.worker.url,
            self.matched_prefix_blocks as u64,
            self.prompt_blocks as u64,
        );
        metrics::record_ttft(self.policy, ttft.as_secs_f64());
        metrics::record_request_duration(self.policy, total.as_secs_f64());
        metrics::record_tokens_generated(&self.worker.url, tokens);
    }
}

struct ProxyStreamState {
    inner: Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>>,
    telemetry: RequestTelemetry,
    upstream_prefix_hit: Option<String>,
    /// The upstream's `x-completion-tokens` header, if it sent one. Used only
    /// when the body itself carries no token count.
    completion_tokens: Option<u64>,
    streaming: bool,
    meter: CompletionMeter,
    done_sent: bool,
    first_chunk_after: Option<Duration>,
    errored: bool,
}

/// Stream the upstream body back to the client without buffering the whole
/// response. In streaming mode, guarantees the SSE stream is terminated with
/// `data: [DONE]` even if the upstream omits it, and meters tokens as they pass.
/// An upstream that dies mid-stream is reported to the client as a broken body,
/// never as a clean end of stream. Emits the per-request log record and metrics (TTFT,
/// total latency, tokens, ...) — and drops the in-flight guard — once the body
/// is fully drained.
fn proxy_stream(
    upstream: reqwest::Response,
    telemetry: RequestTelemetry,
    upstream_prefix_hit: Option<String>,
    completion_tokens: Option<u64>,
    streaming: bool,
) -> impl Stream<Item = Result<Bytes, io::Error>> + Send {
    let state = ProxyStreamState {
        inner: Box::pin(upstream.bytes_stream()),
        telemetry,
        upstream_prefix_hit,
        completion_tokens,
        streaming,
        meter: CompletionMeter::new(streaming),
        done_sent: false,
        first_chunk_after: None,
        errored: false,
    };
    unfold(state, |mut state| async move {
        if state.errored {
            return None;
        }
        match state.inner.next().await {
            Some(Ok(chunk)) => {
                if state.first_chunk_after.is_none() {
                    state.first_chunk_after = Some(state.telemetry.started.elapsed());
                }
                state.meter.observe(&chunk);
                Some((Ok(chunk), state))
            }
            Some(Err(error)) => {
                warn!(
                    request_id = %state.telemetry.request_id,
                    worker = %state.telemetry.worker.url,
                    %error,
                    "upstream stream error"
                );
                state.errored = true;
                metrics::record_request(&state.telemetry.worker.url, state.telemetry.policy, 502);
                Some((Err(io::Error::other(error.to_string())), state))
            }
            None => {
                if state.streaming && !state.meter.done_seen() && !state.done_sent {
                    state.done_sent = true;
                    Some((Ok(Bytes::from_static(b"data: [DONE]\n\n")), state))
                } else {
                    let ttft = state
                        .first_chunk_after
                        .unwrap_or_else(|| state.telemetry.started.elapsed());
                    let tokens = state
                        .meter
                        .tokens()
                        .or(state.completion_tokens)
                        .unwrap_or(0);
                    state.telemetry.finish(
                        ttft,
                        state.telemetry.started.elapsed(),
                        state.upstream_prefix_hit.as_deref(),
                        tokens,
                    );
                    None
                }
            }
        }
    })
}

fn prefix_hit_header(upstream: &reqwest::Response) -> Option<String> {
    upstream
        .headers()
        .get("x-kv-prefix-hit")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

fn completion_tokens_header(upstream: &reqwest::Response) -> Option<u64> {
    upstream
        .headers()
        .get("x-completion-tokens")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
}

/// Pass an engine's 4xx through unchanged. The request was at fault (unknown
/// model, prompt over the context limit, ...), so the client needs the engine's
/// own explanation and must not be invited to retry as it would after a 502.
fn forward_client_error(
    upstream: reqwest::Response,
    worker: &Worker,
    request_id: &str,
) -> Response {
    let mut builder = Response::builder()
        .status(upstream.status())
        .header("x-request-id", request_id)
        .header("x-router-worker", &worker.url);
    if let Some(content_type) = upstream.headers().get(header::CONTENT_TYPE) {
        builder = builder.header(header::CONTENT_TYPE, content_type);
    }
    let body = Body::from_stream(upstream.bytes_stream().map_err(io::Error::other));
    builder.body(body).unwrap_or_else(|error| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            error.to_string(),
        )
        .into_response()
    })
}

/// Build the client-facing response around an upstream body stream, forwarding
/// the KV-hit and completion-token headers so observability tooling can read
/// them without contacting the upstream directly.
fn build_response(
    upstream: reqwest::Response,
    telemetry: RequestTelemetry,
    upstream_prefix_hit: Option<String>,
    completion_tokens: Option<u64>,
    streaming: bool,
) -> Result<Response, ApiError> {
    let request_id = telemetry.request_id.clone();
    let worker_url = telemetry.worker.url.clone();
    let matched_blocks = telemetry.matched_prefix_blocks;
    let stream = proxy_stream(
        upstream,
        telemetry,
        upstream_prefix_hit.clone(),
        completion_tokens,
        streaming,
    );
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header("x-request-id", request_id)
        .header("x-router-worker", worker_url)
        .header("x-router-matched-prefix", matched_blocks);
    if let Some(hit) = upstream_prefix_hit {
        builder = builder.header("x-kv-prefix-hit", hit);
    }
    if let Some(tokens) = completion_tokens {
        builder = builder.header("x-completion-tokens", tokens);
    }
    if streaming {
        builder = builder
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache");
    } else {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
    }
    builder.body(Body::from_stream(stream)).map_err(|error| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            error.to_string(),
        )
    })
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/metrics", get(metrics))
        .with_state(state)
}

/// Liveness: the process is up.
pub async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

/// Readiness: ready once at least one worker has passed a health probe.
pub async fn ready(State(state): State<AppState>) -> Response {
    let healthy = state.registry.healthy_count();
    let body = Json(json!({ "status": "ready", "healthy_workers": healthy }));
    if state.registry.any_healthy() {
        (StatusCode::OK, body).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, body).into_response()
    }
}

pub async fn metrics(State(state): State<AppState>) -> Response {
    metrics::refresh_gauges(&state);
    let body = state.prometheus.render();
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

/// Pass through `/v1/models` from the first healthy worker.
pub async fn list_models(State(state): State<AppState>) -> Result<Response, ApiError> {
    let healthy = state.registry.healthy_workers();
    let worker = healthy.first().ok_or_else(ApiError::no_healthy_workers)?;
    let upstream_url = format!("{}/v1/models", worker.url.trim_end_matches('/'));
    let upstream = state
        .client
        .get(upstream_url)
        .send()
        .await
        .map_err(|error| ApiError::upstream(worker, error.to_string()))?;
    if !upstream.status().is_success() {
        return Err(ApiError::upstream(
            worker,
            format!("upstream returned {}", upstream.status()),
        ));
    }
    let body = Body::from_stream(
        upstream
            .bytes_stream()
            .map(|item| item.map_err(|error| io::Error::other(error.to_string()))),
    );
    Ok(([(header::CONTENT_TYPE, "application/json")], body).into_response())
}

/// OpenAI-compatible chat completions. Dispatches to the single-phase proxy or
/// the two-phase (prefill -> KV transfer -> decode) disaggregated flow.
///
/// Note: axum 0.7 only implements `FromRequest` for `Result<T, T::Rejection>`,
/// so the extractor returns `JsonRejection` and we map it to `ApiError` (which
/// yields a 400) immediately. axum 0.8 generalized this to `Result<T, E>`.
pub async fn chat_completions(
    State(state): State<AppState>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let payload = payload.map_err(ApiError::from)?;
    let request_id = uuid::Uuid::new_v4().to_string();
    let span_request_id = request_id.clone();
    async move {
        let Json(request) = payload;
        if state.config.routing_policy == RoutingPolicy::Disaggregated {
            serve_disaggregated(&state, &request, &request_id).await
        } else {
            serve_proxied(&state, &request, &request_id).await
        }
    }
    .instrument(info_span!("chat_completion", request_id = %span_request_id))
    .await
}

/// Route to a single worker and stream the upstream response back unchanged
/// (`round_robin` and `cache_aware` policies).
async fn serve_proxied(
    state: &AppState,
    request: &ChatCompletionRequest,
    request_id: &str,
) -> Result<Response, ApiError> {
    let decision = match state.router.select_for_chat(request) {
        Ok(decision) => decision,
        Err(error) => {
            warn!(request_id, %error, "no worker selected");
            metrics::record_request("unrouted", state.router.policy(), 503);
            return Err(ApiError::from(error));
        }
    };
    let worker = decision.worker;
    let guard = InflightGuard::acquire(&state.router.inflight(), worker.id);
    let upstream_url = format!("{}/v1/chat/completions", worker.url.trim_end_matches('/'));

    // Clock starts before the upstream call so TTFT (first body byte) and total
    // latency include upstream queueing; otherwise non-streaming responses,
    // which arrive fully formed, would report a zero TTFT.
    let started = Instant::now();
    let upstream = state
        .client
        .post(upstream_url)
        .json(request)
        .send()
        .await
        .map_err(|error| {
            metrics::record_request(&worker.url, state.router.policy(), 502);
            ApiError::upstream(&worker, error.to_string())
        })?;

    if !upstream.status().is_success() {
        error!(
            request_id,
            worker = %worker.url,
            status = upstream.status().as_u16(),
            "upstream rejected request"
        );
        if upstream.status().is_client_error() {
            metrics::record_request(
                &worker.url,
                state.router.policy(),
                upstream.status().as_u16(),
            );
            return Ok(forward_client_error(upstream, &worker, request_id));
        }
        metrics::record_request(&worker.url, state.router.policy(), 502);
        return Err(ApiError::upstream(
            &worker,
            format!("upstream returned {}", upstream.status()),
        ));
    }

    let upstream_prefix_hit = prefix_hit_header(&upstream);
    let completion_tokens = completion_tokens_header(&upstream);
    let telemetry = RequestTelemetry {
        request_id: request_id.to_string(),
        worker: worker.clone(),
        policy: state.router.policy(),
        matched_prefix_blocks: decision.matched_prefix_len,
        prompt_blocks: decision.prompt_blocks,
        score: decision.score,
        started,
        _guard: guard,
        details: CompletionDetails::Single,
    };
    build_response(
        upstream,
        telemetry,
        upstream_prefix_hit,
        completion_tokens,
        request.stream,
    )
}

/// Two-phase routing for the `disaggregated` policy: prefill on a `prefill`
/// pool worker, simulated KV transfer, then decode on a `decode` pool worker
/// whose stream is what the client actually sees.
async fn serve_disaggregated(
    state: &AppState,
    request: &ChatCompletionRequest,
    request_id: &str,
) -> Result<Response, ApiError> {
    let prompt = request.canonical_prompt();
    let chain = chain_hash(&prompt, state.config.prompt_block_chars);
    let policy = state.router.policy();

    // ---- prefill phase: materialize the KV cache ---------------------------
    let prefill = state
        .router
        .select_in_pool(Pool::Prefill, &chain)
        .map_err(|error| {
            warn!(request_id, pool = "prefill", %error, "no worker selected in pool");
            metrics::record_request("unrouted", policy, 503);
            ApiError::from(error)
        })?;
    let prefill_url = format!(
        "{}/v1/chat/completions",
        prefill.worker.url.trim_end_matches('/')
    );
    let prefill_ms = {
        let _guard = InflightGuard::acquire(&state.router.inflight(), prefill.worker.id);
        let started = Instant::now();
        let prefill_response = state
            .client
            .post(prefill_url)
            .json(request)
            .header("x-router-phase", "prefill")
            .send()
            .await
            .map_err(|error| {
                metrics::record_request(&prefill.worker.url, policy, 502);
                ApiError::upstream(&prefill.worker, error.to_string())
            })?;
        if !prefill_response.status().is_success() {
            metrics::record_request(&prefill.worker.url, policy, 502);
            return Err(ApiError::upstream(
                &prefill.worker,
                format!("prefill phase returned {}", prefill_response.status()),
            ));
        }
        let mut body = prefill_response.bytes_stream();
        while let Some(chunk) = body.next().await {
            if let Err(error) = chunk {
                warn!(
                    request_id,
                    worker = %prefill.worker.url,
                    %error,
                    "error draining prefill response"
                );
                break;
            }
        }
        started.elapsed().as_millis() as u64
    }; // prefill in-flight guard drops here

    // ---- KV transfer: move the blocks to the decode worker -----------------
    let decode = state
        .router
        .select_in_pool(Pool::Decode, &chain)
        .map_err(|error| {
            warn!(request_id, pool = "decode", %error, "no worker selected in pool");
            metrics::record_request("unrouted", policy, 503);
            ApiError::from(error)
        })?;
    let transfer_started = Instant::now();
    state
        .kv_transfer
        .transfer(prefill.worker.id, decode.worker.id, chain.len())
        .await
        .map_err(|error| {
            metrics::record_request(&decode.worker.url, policy, 502);
            ApiError::from(error)
        })?;
    let kv_transfer_ms = transfer_started.elapsed().as_millis() as u64;
    metrics::record_kv_transfer(kv_transfer_ms as f64 / 1000.0);

    // ---- decode phase: what the client actually sees -----------------------
    let guard = InflightGuard::acquire(&state.router.inflight(), decode.worker.id);
    let started = Instant::now();
    let decode_url = format!(
        "{}/v1/chat/completions",
        decode.worker.url.trim_end_matches('/')
    );
    let decode_response = state
        .client
        .post(decode_url)
        .json(request)
        .header("x-router-phase", "decode")
        .send()
        .await
        .map_err(|error| {
            metrics::record_request(&decode.worker.url, policy, 502);
            ApiError::upstream(&decode.worker, error.to_string())
        })?;
    if !decode_response.status().is_success() {
        error!(
            request_id,
            worker = %decode.worker.url,
            status = decode_response.status().as_u16(),
            "decode phase failed"
        );
        metrics::record_request(&decode.worker.url, policy, 502);
        return Err(ApiError::upstream(
            &decode.worker,
            format!("decode phase returned {}", decode_response.status()),
        ));
    }

    let upstream_prefix_hit = prefix_hit_header(&decode_response);
    let completion_tokens = completion_tokens_header(&decode_response);
    let telemetry = RequestTelemetry {
        request_id: request_id.to_string(),
        worker: decode.worker.clone(),
        policy,
        matched_prefix_blocks: decode.matched_prefix_len,
        prompt_blocks: decode.prompt_blocks,
        score: decode.score,
        started,
        _guard: guard,
        details: CompletionDetails::Disaggregated {
            prefill_worker: prefill.worker.url,
            prefill_ms,
            kv_transfer_ms,
        },
    };
    build_response(
        decode_response,
        telemetry,
        upstream_prefix_hit,
        completion_tokens,
        request.stream,
    )
}
