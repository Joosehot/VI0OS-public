//! Mixed load across every model of an OpenAI-compatible server.
//! `loadtest [--url http://127.0.0.1:6060] [--requests 200] [--concurrency 8]
//!           [--max-tokens 48] [--seed 60] [--label vi0os] [--out FILE]`
//!
//! Each client is a tenant. It mostly keeps asking the model it asked last
//! (stickiness 0.7) and otherwise picks one by Zipf popularity; one request in
//! ten is high priority. Requests stream, so TTFT is the first generated token.
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

const PROMPTS: &[&str] = &[
    "Explain in two sentences what a page cache is.",
    "Write a haiku about graphics cards.",
    "List three uses of a priority queue.",
    "What is the difference between a process and a thread?",
    "Give a short definition of latency and throughput.",
    "Describe how least-recently-used eviction works.",
    "Why is pinned memory faster for GPU transfers?",
    "Summarise what an operating system scheduler does.",
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone)]
struct Sample {
    model: usize,
    ok: bool,
    ttft: f64,
    total: f64,
    tokens: u64,
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let url = value("--url").unwrap_or_else(|| "http://127.0.0.1:6060".into());
    let requests: usize = value("--requests").and_then(|v| v.parse().ok()).unwrap_or(200);
    let concurrency: usize = value("--concurrency").and_then(|v| v.parse().ok()).unwrap_or(8);
    let max_tokens: u64 = value("--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(48);
    let seed: u64 = value("--seed").and_then(|v| v.parse().ok()).unwrap_or(60);
    let label = value("--label").unwrap_or_else(|| "vi0os".into());

    let http = reqwest::Client::new();
    let models: Vec<String> = match http.get(format!("{url}/v1/models")).send().await {
        Ok(r) => r.json::<Value>().await.ok(),
        Err(_) => None,
    }
    .and_then(|v| v["data"].as_array().map(|a| a.iter().filter_map(|m| m["id"].as_str().map(String::from)).collect()))
    .unwrap_or_else(|| {
        eprintln!("loadtest: no /v1/models at {url}");
        std::process::exit(2)
    });
    // `--models a,b`: exactly these, served or not (a model the server lacks shows as errors).
    let models: Vec<String> = match value("--models") {
        Some(list) => list.split(',').map(str::trim).filter(|m| !m.is_empty()).map(String::from).collect(),
        None => models,
    };
    if models.is_empty() {
        eprintln!("loadtest: none of the asked models is served at {url}");
        std::process::exit(2);
    }
    // Zipf popularity in a seeded order, so no model is always the favourite.
    let mut rng = Rng(seed.max(1) * 0x9E37_79B9_7F4A_7C15);
    let mut order: Vec<usize> = (0..models.len()).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, (rng.next() * (i + 1) as f64) as usize);
    }
    let mut weight = vec![0.0; models.len()];
    for (rank, &m) in order.iter().enumerate() {
        weight[m] = 1.0 / (rank + 1) as f64;
    }
    let weight = Arc::new(weight);

    let left = Arc::new(Mutex::new(requests));
    let samples = Arc::new(Mutex::new(Vec::new()));
    let t0 = Instant::now();
    let mut clients = Vec::new();
    for c in 0..concurrency {
        let (http, url, models, weight, left, samples) =
            (http.clone(), url.clone(), models.clone(), weight.clone(), left.clone(), samples.clone());
        clients.push(tokio::spawn(async move {
            let mut rng = Rng((seed + c as u64 + 1) * 0xD1B5_4A32_D192_ED03);
            let mut current = pick(&weight, &mut rng);
            loop {
                {
                    let mut l = left.lock().await;
                    if *l == 0 {
                        break;
                    }
                    *l -= 1;
                }
                if rng.next() > 0.7 {
                    current = pick(&weight, &mut rng);
                }
                let prompt = PROMPTS[(rng.next() * PROMPTS.len() as f64) as usize % PROMPTS.len()];
                let high = rng.next() < 0.1;
                let s = one(&http, &url, &models[current], current, prompt, max_tokens, high, c).await;
                samples.lock().await.push(s);
            }
        }));
    }
    for c in clients {
        let _ = c.await;
    }
    let wall = t0.elapsed().as_secs_f64();
    let samples = samples.lock().await.clone();
    let swaps = http.get(format!("{url}/metrics")).send().await.ok();
    let swaps = match swaps {
        Some(r) => r.json::<Value>().await.ok(),
        None => None,
    };
    report(&label, &models, &samples, wall, swaps, value("--out"));
}

fn pick(w: &[f64], rng: &mut Rng) -> usize {
    let mut x = rng.next() * w.iter().sum::<f64>();
    for (i, &v) in w.iter().enumerate() {
        if x < v {
            return i;
        }
        x -= v;
    }
    w.len() - 1
}

#[allow(clippy::too_many_arguments)]
async fn one(
    http: &reqwest::Client,
    url: &str,
    name: &str,
    model: usize,
    prompt: &str,
    max_tokens: u64,
    high: bool,
    client: usize,
) -> Sample {
    let body = json!({
        "model": name,
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": true,
        "user": format!("client-{client}"),
    });
    let t = Instant::now();
    let mut s = Sample { model, ok: false, ttft: 0.0, total: 0.0, tokens: 0 };
    let req = http
        .post(format!("{url}/v1/chat/completions"))
        .header("x-vi0os-priority", if high { "high" } else { "normal" })
        .timeout(Duration::from_secs(600))
        .json(&body);
    let resp = match req.send().await {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            eprintln!("{name}: HTTP {}: {}", r.status(), r.text().await.unwrap_or_default());
            return s;
        }
        Err(e) => {
            eprintln!("{name}: {e}");
            return s;
        }
    };
    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else { return s };
        buf.extend_from_slice(&chunk);
        while let Some(end) = buf.windows(2).position(|w| w == b"\n\n") {
            let event: Vec<u8> = buf.drain(..end + 2).collect();
            let text = String::from_utf8_lossy(&event);
            let Some(data) = text.trim().strip_prefix("data:") else { continue };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            let piece = v["choices"][0]["delta"]["content"].as_str().unwrap_or("");
            if !piece.is_empty() {
                if s.tokens == 0 {
                    s.ttft = t.elapsed().as_secs_f64();
                }
                s.tokens += 1;
            }
        }
    }
    s.total = t.elapsed().as_secs_f64();
    s.ok = s.tokens > 0;
    s
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn report(label: &str, models: &[String], samples: &[Sample], wall: f64, server: Option<Value>, out: Option<String>) {
    let row = |name: &str, s: Vec<&Sample>| {
        let ok: Vec<&Sample> = s.iter().copied().filter(|x| x.ok).collect();
        let mut ttft: Vec<f64> = ok.iter().map(|x| x.ttft).collect();
        let mut total: Vec<f64> = ok.iter().map(|x| x.total).collect();
        let decode: Vec<f64> = ok
            .iter()
            .filter(|x| x.tokens > 1 && x.total > x.ttft)
            .map(|x| (x.tokens - 1) as f64 / (x.total - x.ttft))
            .collect();
        let tokens: u64 = ok.iter().map(|x| x.tokens).sum();
        let r = json!({
            "model": name, "requests": s.len(), "errors": s.len() - ok.len(),
            "ttft_p50_s": pct(&mut ttft, 0.5), "ttft_p95_s": pct(&mut ttft, 0.95),
            "latency_p50_s": pct(&mut total, 0.5), "latency_p95_s": pct(&mut total, 0.95),
            "decode_tok_s": decode.iter().sum::<f64>() / decode.len().max(1) as f64,
            "tokens": tokens,
        });
        println!(
            "| {name} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.0} |",
            s.len(),
            s.len() - ok.len(),
            r["ttft_p50_s"].as_f64().unwrap_or(f64::NAN),
            r["ttft_p95_s"].as_f64().unwrap_or(f64::NAN),
            r["latency_p50_s"].as_f64().unwrap_or(f64::NAN),
            r["latency_p95_s"].as_f64().unwrap_or(f64::NAN),
            r["decode_tok_s"].as_f64().unwrap_or(f64::NAN),
        );
        r
    };
    println!("\n{label}: {} requests in {wall:.1}s\n", samples.len());
    println!("| model | n | errors | TTFT p50 s | TTFT p95 s | latency p50 s | latency p95 s | decode tok/s |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut rows = Vec::new();
    for (i, m) in models.iter().enumerate() {
        rows.push(row(m, samples.iter().filter(|s| s.model == i).collect()));
    }
    let all = row("**all**", samples.iter().collect());
    let tokens: u64 = samples.iter().filter(|s| s.ok).map(|s| s.tokens).sum();
    println!("\nthroughput: {:.1} tokens/s, {:.2} requests/s", tokens as f64 / wall, samples.len() as f64 / wall);

    let mut swaps = json!({});
    if let Some(models) = server.as_ref().and_then(|v| v["metrics"]["models"].as_array()) {
        let mut by: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for m in models {
            for s in m["swaps"].as_array().into_iter().flatten() {
                by.entry(s["kind"].as_str().unwrap_or("?").into()).or_default().push(s["ms"].as_f64().unwrap_or(0.0));
            }
        }
        println!("\n| swap kind | count | mean ms | max ms |\n|---|---:|---:|---:|");
        for (k, v) in &by {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let max = v.iter().copied().fold(0.0, f64::max);
            println!("| {k} | {} | {mean:.0} | {max:.0} |", v.len());
            swaps[k] = json!({ "count": v.len(), "mean_ms": mean, "max_ms": max });
        }
    }
    let result = json!({
        "label": label, "wall_s": wall, "requests": samples.len(),
        "throughput_tok_s": tokens as f64 / wall, "all": all, "models": rows, "swaps": swaps,
    });
    if let Some(path) = out {
        if let Err(e) = std::fs::write(&path, serde_json::to_string_pretty(&result).unwrap_or_default()) {
            eprintln!("loadtest: {path}: {e}");
        }
    }
}
