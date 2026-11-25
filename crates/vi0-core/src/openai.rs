#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use crate::json::{self, Json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority { Low, Normal, High }

impl Priority {
    pub fn parse(s: &str) -> Option<Priority> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Priority::Low),
            "normal" => Some(Priority::Normal),
            "high" => Some(Priority::High),
            _ => None,
        }
    }
    pub fn level(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message { pub role: String, pub content: String }

#[derive(Clone, Debug, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub user: Option<String>,
    pub priority: Option<Priority>,
    pub stop: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError { pub status: u16, pub message: String }

fn bad(msg: &str) -> ApiError {
    ApiError { status: 400, message: msg.to_string() }
}

fn opt<'a>(v: &'a Json, key: &str) -> Option<&'a Json> {
    v.get(key).filter(|x| !x.is_null())
}

fn ranged(v: &Json, key: &str, hi: f64) -> Result<Option<f32>, ApiError> {
    match opt(v, key) {
        None => Ok(None),
        Some(x) => match x.as_f64() {
            Some(f) if f >= 0.0 && f <= hi => Ok(Some(f as f32)),
            _ => Err(bad(&format!("invalid {}", key))),
        },
    }
}

pub fn parse_chat(body: &str) -> Result<ChatRequest, ApiError> {
    let v = json::parse(body).map_err(|e| bad(&format!("invalid JSON at {}: {}", e.pos, e.msg)))?;
    let model = v.get("model").and_then(|m| m.as_str()).ok_or_else(|| bad("missing model"))?.to_string();
    let msgs = v.get("messages").and_then(|m| m.as_array()).ok_or_else(|| bad("missing messages"))?;
    if msgs.is_empty() {
        return Err(bad("empty messages"));
    }
    let mut messages = Vec::new();
    for m in msgs {
        let role = m.get("role").and_then(|r| r.as_str()).ok_or_else(|| bad("message without role"))?.to_string();
        let content = match m.get("content") {
            None | Some(Json::Null) => String::new(),
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Arr(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(|t| t.as_str())).collect(),
            _ => return Err(bad("invalid content")),
        };
        messages.push(Message { role, content });
    }
    let max_tokens = match opt(&v, "max_tokens").or_else(|| opt(&v, "max_completion_tokens")) {
        None => None,
        Some(x) => Some(x.as_u64().filter(|n| *n <= u32::MAX as u64).ok_or_else(|| bad("invalid max_tokens"))? as u32),
    };
    let temperature = ranged(&v, "temperature", 2.0)?;
    let top_p = ranged(&v, "top_p", 1.0)?;
    let seed = match opt(&v, "seed") {
        None => None,
        Some(x) => Some(x.as_u64().ok_or_else(|| bad("invalid seed"))?),
    };
    let stream = match opt(&v, "stream") {
        None => false,
        Some(x) => x.as_bool().ok_or_else(|| bad("invalid stream"))?,
    };
    let user = match opt(&v, "user") {
        None => None,
        Some(x) => Some(x.as_str().ok_or_else(|| bad("invalid user"))?.to_string()),
    };
    let priority = match opt(&v, "priority") {
        None => None,
        Some(x) => Some(x.as_str().and_then(Priority::parse).ok_or_else(|| bad("invalid priority"))?),
    };
    let stop = match opt(&v, "stop") {
        None => Vec::new(),
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Arr(a)) => {
            let mut out = Vec::new();
            for s in a {
                out.push(s.as_str().ok_or_else(|| bad("invalid stop"))?.to_string());
            }
            out
        }
        _ => return Err(bad("invalid stop")),
    };
    Ok(ChatRequest { model, messages, max_tokens, temperature, top_p, seed, stream, user, priority, stop })
}

fn usage_json(p: u32, c: u32) -> Json {
    json::obj(vec![
        ("prompt_tokens", json::num(p as f64)),
        ("completion_tokens", json::num(c as f64)),
        ("total_tokens", json::num(p as f64 + c as f64)),
    ])
}

pub fn chunk_json(id: &str, created: u64, model: &str, content: Option<&str>, role: bool, finish: Option<&str>, usage: Option<(u32, u32)>) -> String {
    let mut delta = Json::Obj(Vec::new());
    if role {
        delta.set("role", json::str("assistant"));
    }
    if let Some(c) = content {
        delta.set("content", json::str(c));
    }
    let choice = json::obj(vec![
        ("index", json::num(0.0)),
        ("delta", delta),
        ("finish_reason", finish.map(json::str).unwrap_or(Json::Null)),
    ]);
    let mut out = json::obj(vec![
        ("id", json::str(id)),
        ("object", json::str("chat.completion.chunk")),
        ("created", json::num(created as f64)),
        ("model", json::str(model)),
        ("choices", Json::Arr(vec![choice])),
    ]);
    if let Some((p, c)) = usage {
        out.set("usage", usage_json(p, c));
    }
    out.to_string()
}

pub fn completion_json(id: &str, created: u64, model: &str, content: &str, finish: &str, prompt_tokens: u32, completion_tokens: u32) -> String {
    let message = json::obj(vec![("role", json::str("assistant")), ("content", json::str(content))]);
    let choice = json::obj(vec![("index", json::num(0.0)), ("message", message), ("finish_reason", json::str(finish))]);
    json::obj(vec![
        ("id", json::str(id)),
        ("object", json::str("chat.completion")),
        ("created", json::num(created as f64)),
        ("model", json::str(model)),
        ("choices", Json::Arr(vec![choice])),
        ("usage", usage_json(prompt_tokens, completion_tokens)),
    ])
    .to_string()
}

pub fn error_json(err: &ApiError) -> String {
    let inner = json::obj(vec![
        ("message", json::str(&err.message)),
        ("type", json::str("vi0os")),
        ("code", json::num(err.status as f64)),
    ]);
    json::obj(vec![("error", inner)]).to_string()
}

pub fn models_json(names: &[&str], created: u64) -> String {
    let data = names
        .iter()
        .map(|n| json::obj(vec![
            ("id", json::str(n)),
            ("object", json::str("model")),
            ("created", json::num(created as f64)),
            ("owned_by", json::str("vi0os")),
        ]))
        .collect();
    json::obj(vec![("object", json::str("list")), ("data", Json::Arr(data))]).to_string()
}
