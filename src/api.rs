//! OpenAI-compatible HTTP front: routes by "model", streams the worker's answer through.
use crate::metrics::Metrics;
use crate::scheduler::{Handle, Lease};
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct App {
    pub sched: Handle,
    pub names: Vec<String>,
    pub metrics: Arc<Metrics>,
    pub http: reqwest::Client,
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/metrics", get(metrics))
        .layer(tower_http::catch_panic::CatchPanicLayer::new())
        .with_state(app)
}

pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_default()
}

fn error(status: u16, message: impl Into<String>) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let body = json!({ "error": { "message": message.into(), "type": "vi0os", "code": status } });
    (code, Json(body)).into_response()
}

async fn chat(
    State(app): State<Arc<App>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let t0 = Instant::now();
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return error(400, format!("invalid JSON: {e}")),
    };
    let Some(name) = req.get("model").and_then(Value::as_str).map(str::to_string) else {
        return error(400, "missing \"model\"");
    };
    let Some(model) = app.names.iter().position(|n| *n == name) else {
        return error(404, format!("unknown model {name:?}; known: {}", app.names.join(", ")));
    };
    let header = |k: &str| headers.get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
    let priority_text = header("x-vi0os-priority")
        .or_else(|| req.get("priority").and_then(Value::as_str).map(str::to_string));
    let priority = match priority_text.as_deref() {
        Some("high") => 2,
        Some("low") => 0,
        _ => 1,
    };
    let tenant = header("x-vi0os-tenant")
        .or_else(|| req.get("user").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| addr.ip().to_string());
    if let Some(o) = req.as_object_mut() {
        o.remove("priority");
    }
    let lease = match app.sched.submit(model, priority, tenant).await {
        Ok(l) => l,
        Err(r) => return error(r.status, r.message),
    };
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", lease.port);
    let upstream = match app.http.post(url).json(&req).send().await {
        Ok(r) => r,
        Err(e) => {
            app.metrics.request(model, 0.0, 0.0, false);
            return error(502, format!("worker for {name} did not answer: {e}"));
        }
    };
    let status = upstream.status().as_u16();
    let kind = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or(header::HeaderValue::from_static("application/json"));
    let mut track = Track { lease: Some(lease), metrics: app.metrics.clone(), model, t0, first: None, ok: status < 400 };
    let stream = upstream.bytes_stream().map(move |chunk| {
        let t = &mut track; // capture the whole Track, so the lease lives as long as the stream
        match &chunk {
            Ok(b) if t.first.is_none() && has_token(b) => t.first = Some(t.t0.elapsed()),
            Err(_) => t.ok = false,
            _ => {}
        }
        chunk
    });
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    resp.headers_mut().insert(header::CONTENT_TYPE, kind);
    resp
}

/// True when a chunk carries generated text (`"content":"` followed by something).
fn has_token(b: &[u8]) -> bool {
    const KEY: &[u8] = b"\"content\":\"";
    b.windows(KEY.len() + 1).any(|w| w.starts_with(KEY) && w[KEY.len()] != b'"')
}

/// Holds the worker slot for as long as the response streams; records the request when dropped.
struct Track {
    lease: Option<Lease>,
    metrics: Arc<Metrics>,
    model: usize,
    t0: Instant,
    first: Option<Duration>,
    ok: bool,
}

impl Drop for Track {
    fn drop(&mut self) {
        self.lease.take();
        let total = self.t0.elapsed().as_secs_f64() * 1e3;
        let ttft = self.first.map_or(total, |d| d.as_secs_f64() * 1e3);
        self.metrics.request(self.model, ttft, total, self.ok);
    }
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let data: Vec<Value> = app.names.iter().map(|n| json!({ "id": n, "object": "model", "owned_by": "vi0os" })).collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn metrics(State(app): State<Arc<App>>) -> Response {
    match app.sched.snapshot().await {
        Some(state) => Json(json!({ "state": state, "metrics": app.metrics.report() })).into_response(),
        None => error(503, "scheduler unavailable"),
    }
}
