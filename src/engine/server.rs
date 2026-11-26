//! `vi0os worker`: one model in one process, served over loopback HTTP in the
//! OpenAI chat format. The daemon starts, watches and kills these processes.
use super::{Model, Out, Params, Seq, MAX_SEQS};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{mpsc, Arc};
use tokio::sync::mpsc as tmpsc;

enum Piece {
    Text(String),
    Done { finish: &'static str, prompt: usize, completion: usize },
    Error(String),
}

struct Job {
    messages: Vec<(String, String)>,
    params: Params,
    out: tmpsc::UnboundedSender<Piece>,
}

struct App {
    name: String,
    jobs: mpsc::Sender<Job>,
}

/// Loads the model, then serves until killed. Exit code 3 means the load failed.
pub fn main(model: &std::path::Path, ctx: usize, port: u16, name: String) {
    let t = std::time::Instant::now();
    let m = match super::Gpu::open(0).and_then(|g| Model::load(model, ctx, g)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("vi0os worker: load failed: {e}");
            std::process::exit(3);
        }
    };
    eprintln!("vi0os worker: {name} ({:?}) loaded in {:.2}s, ctx {ctx}", m.hp.arch, t.elapsed().as_secs_f64());
    let (tx, rx) = mpsc::channel::<Job>();
    // The model lives on this thread, which runs every request in one batch.
    std::thread::spawn(move || engine(m, rx));
    let app = Arc::new(App { name, jobs: tx });
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async move {
        let router = Router::new()
            .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
            .route("/v1/chat/completions", post(chat))
            .with_state(app);
        let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("vi0os worker: port {port}: {e}");
                std::process::exit(3);
            }
        };
        let _ = axum::serve(listener, router).await;
    });
}

/// Continuous batching: each pass of the loop takes in new requests while KV pages
/// last, runs one step for every live sequence and sends out what each one got.
fn engine(m: Model, rx: mpsc::Receiver<Job>) {
    let mut pages = m.pages();
    let mut waiting: VecDeque<(Vec<u32>, Params, tmpsc::UnboundedSender<Piece>)> = VecDeque::new();
    let mut seqs: Vec<Seq> = Vec::new();
    let mut outs: Vec<tmpsc::UnboundedSender<Piece>> = Vec::new();
    loop {
        if seqs.is_empty() && waiting.is_empty() {
            match rx.recv() {
                Ok(job) => waiting.push_back((m.encode(&m.chat_prompt(&job.messages)), job.params, job.out)),
                Err(_) => return,
            }
        }
        for job in rx.try_iter() {
            waiting.push_back((m.encode(&m.chat_prompt(&job.messages)), job.params, job.out));
        }
        while seqs.len() < MAX_SEQS {
            let Some((tokens, params, out)) = waiting.pop_front() else { break };
            match m.seq(tokens.clone(), params, &mut pages) {
                Ok(Some(s)) => {
                    seqs.push(s);
                    outs.push(out);
                }
                Ok(None) => {
                    waiting.push_front((tokens, params, out));
                    break;
                }
                Err(e) => {
                    let _ = out.send(Piece::Error(e));
                }
            }
        }
        if seqs.is_empty() {
            continue;
        }
        let mut gone: Vec<bool> = outs.iter().map(|o| o.is_closed()).collect();
        match m.step_seqs(&mut seqs) {
            Ok(events) => {
                for (i, out) in events {
                    if gone[i] {
                        continue;
                    }
                    match out {
                        Out::Text(t) => gone[i] = outs[i].send(Piece::Text(t)).is_err(),
                        Out::Done(finish) => {
                            let (prompt, completion) = (seqs[i].prompt_len(), seqs[i].completion());
                            let _ = outs[i].send(Piece::Done { finish, prompt, completion });
                            gone[i] = true;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("vi0os worker: step failed: {e}");
                for o in &outs {
                    let _ = o.send(Piece::Error(e.clone()));
                }
                gone.iter_mut().for_each(|g| *g = true);
            }
        }
        for i in (0..seqs.len()).rev() {
            if gone[i] {
                pages.give(std::mem::take(&mut seqs.swap_remove(i).pages));
                outs.swap_remove(i);
            }
        }
    }
}

fn bad(status: StatusCode, msg: String) -> Response {
    (status, Json(json!({ "error": { "message": msg, "type": "vi0os-worker" } }))).into_response()
}

async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let mut messages = Vec::new();
    for m in req["messages"].as_array().into_iter().flatten() {
        let role = m["role"].as_str().unwrap_or("user").to_string();
        let text = match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
            _ => String::new(),
        };
        messages.push((role, text));
    }
    if messages.is_empty() {
        return bad(StatusCode::BAD_REQUEST, "no messages".into());
    }
    let params = Params {
        max_tokens: req["max_tokens"].as_u64().or(req["max_completion_tokens"].as_u64()).unwrap_or(512) as usize,
        temperature: req["temperature"].as_f64().unwrap_or(0.8) as f32,
        top_p: req["top_p"].as_f64().unwrap_or(0.95) as f32,
        seed: req["seed"].as_u64().unwrap_or_else(|| std::time::UNIX_EPOCH.elapsed().map_or(1, |d| d.as_nanos() as u64)),
    };
    let stream = req["stream"].as_bool().unwrap_or(false);
    let (out, mut rx) = tmpsc::unbounded_channel();
    if app.jobs.send(Job { messages, params, out }).is_err() {
        return bad(StatusCode::SERVICE_UNAVAILABLE, "engine thread gone".into());
    }
    let id = format!("chatcmpl-{}", std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_micros()));
    let created = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_secs());
    let name = app.name.clone();
    if stream {
        let head = json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": name,
            "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": null }] });
        let first = futures_util::stream::once(async move { Ok::<_, std::io::Error>(Bytes::from(format!("data: {head}\n\n"))) });
        let rest = futures_util::stream::unfold(Some(rx), move |state| {
            let (id, name) = (id.clone(), name.clone());
            async move {
                let mut rx = state?;
                let chunk = |delta: Value, finish: Value, usage: Option<Value>| {
                    let mut c = json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": name,
                        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] });
                    if let Some(u) = usage {
                        c["usage"] = u;
                    }
                    format!("data: {c}\n\n")
                };
                match rx.recv().await {
                    Some(Piece::Text(t)) => Some((Ok(Bytes::from(chunk(json!({ "content": t }), Value::Null, None))), Some(rx))),
                    Some(Piece::Done { finish, prompt, completion }) => {
                        let usage = json!({ "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion });
                        let s = chunk(json!({}), json!(finish), Some(usage)) + "data: [DONE]\n\n";
                        Some((Ok(Bytes::from(s)), None))
                    }
                    Some(Piece::Error(e)) => {
                        let s = format!("data: {}\n\n", json!({ "error": { "message": e } }));
                        Some((Ok(Bytes::from(s)), None))
                    }
                    None => None,
                }
            }
        });
        let body = Body::from_stream(futures_util::StreamExt::chain(first, rest));
        let mut resp = Response::new(body);
        resp.headers_mut().insert(header::CONTENT_TYPE, header::HeaderValue::from_static("text/event-stream"));
        return resp;
    }
    let mut text = String::new();
    while let Some(p) = rx.recv().await {
        match p {
            Piece::Text(t) => text += &t,
            Piece::Done { finish, prompt, completion } => {
                return Json(json!({
                    "id": id, "object": "chat.completion", "created": created, "model": name,
                    "choices": [{ "index": 0, "message": { "role": "assistant", "content": text }, "finish_reason": finish }],
                    "usage": { "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion },
                }))
                .into_response()
            }
            Piece::Error(e) => return bad(StatusCode::BAD_REQUEST, e),
        }
    }
    bad(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped".into())
}

