//! Latency, TTFT and swap samples, plus the scheduler's decision log.
use serde::Serialize;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

const KEEP: usize = 4096;
/// Scheduler decisions kept for the screen and the shell's `log`.
const EVENTS: usize = 20;
const RATE_WINDOW_S: f64 = 2.0;

pub struct Metrics {
    started: Instant,
    inner: Mutex<Inner>,
}

struct Inner {
    models: Vec<ModelStats>,
    all_ttft: Samples,
    all_latency: Samples,
    events: VecDeque<String>,
    log: Option<std::fs::File>,
    /// Tokens that went out lately: when, how many.
    tokens: VecDeque<(Instant, u32)>,
}

#[derive(Default)]
struct ModelStats {
    requests: u64,
    errors: u64,
    ttft: Samples,
    latency: Samples,
    swaps: Vec<Swap>,
}

#[derive(Default)]
struct Samples(VecDeque<f64>);

impl Samples {
    fn push(&mut self, v: f64) {
        if self.0.len() == KEEP {
            self.0.pop_front();
        }
        self.0.push_back(v);
    }
    fn pct(&self, p: f64) -> Option<f64> {
        if self.0.is_empty() {
            return None;
        }
        let mut v: Vec<f64> = self.0.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        Some(v[((v.len() - 1) as f64 * p).round() as usize])
    }
}

#[derive(Clone, Serialize)]
pub struct Swap {
    /// "disk→vram", "ram→vram" or "evict".
    pub kind: &'static str,
    pub ms: f64,
    pub at_s: f64,
}

#[derive(Serialize, Default)]
pub struct Latency {
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
}

#[derive(Serialize)]
pub struct ModelReport {
    pub requests: u64,
    pub errors: u64,
    pub ttft: Latency,
    pub latency: Latency,
    pub swaps: Vec<Swap>,
}

#[derive(Serialize)]
pub struct Report {
    pub uptime_s: f64,
    pub ttft: Latency,
    pub latency: Latency,
    pub models: Vec<ModelReport>,
    pub events: Vec<String>,
}

fn lat(s: &Samples) -> Latency {
    Latency { p50_ms: s.pct(0.5), p95_ms: s.pct(0.95) }
}

impl Metrics {
    pub fn new(models: usize, log: Option<std::fs::File>) -> Metrics {
        let inner = Inner {
            models: (0..models).map(|_| ModelStats::default()).collect(),
            all_ttft: Samples::default(),
            all_latency: Samples::default(),
            events: VecDeque::new(),
            log,
            tokens: VecDeque::new(),
        };
        Metrics { started: Instant::now(), inner: Mutex::new(inner) }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        f(&mut g)
    }

    /// A model added while running: its statistics start empty.
    pub fn add_model(&self) {
        self.with(|i| i.models.push(ModelStats::default()))
    }

    /// `n` generated tokens went out to a client just now.
    pub fn tokens(&self, n: u32) {
        let now = Instant::now();
        self.with(|i| {
            i.tokens.push_back((now, n));
            while i.tokens.front().is_some_and(|(t, _)| now.duration_since(*t).as_secs_f64() > RATE_WINDOW_S) {
                i.tokens.pop_front();
            }
        })
    }

    /// Tokens a second over all models, over the last two seconds.
    pub fn tokens_per_s(&self) -> f64 {
        let now = Instant::now();
        self.with(|i| {
            let n: u32 = i.tokens.iter().filter(|(t, _)| now.duration_since(*t).as_secs_f64() <= RATE_WINDOW_S).map(|(_, n)| n).sum();
            n as f64 / RATE_WINDOW_S
        })
    }

    pub fn request(&self, model: usize, ttft_ms: f64, total_ms: f64, ok: bool) {
        self.with(|i| {
            let m = &mut i.models[model];
            m.requests += 1;
            if ok {
                m.ttft.push(ttft_ms);
                m.latency.push(total_ms);
                i.all_ttft.push(ttft_ms);
                i.all_latency.push(total_ms);
            } else {
                m.errors += 1;
            }
        })
    }

    pub fn swap(&self, model: usize, kind: &'static str, ms: f64) {
        let at_s = self.started.elapsed().as_secs_f64();
        self.with(|i| i.models[model].swaps.push(Swap { kind, ms, at_s }))
    }

    /// One scheduler decision, with its reasons: shown live and appended to the log.
    pub fn event(&self, msg: String) {
        let line = format!("[{:8.2}s] {msg}", self.started.elapsed().as_secs_f64());
        self.with(|i| {
            if let Some(f) = &mut i.log {
                let _ = writeln!(f, "{line}");
            }
            if i.events.len() == EVENTS {
                i.events.pop_front();
            }
            i.events.push_back(line);
        })
    }

    pub fn report(&self) -> Report {
        self.with(|i| Report {
            uptime_s: self.started.elapsed().as_secs_f64(),
            ttft: lat(&i.all_ttft),
            latency: lat(&i.all_latency),
            models: i
                .models
                .iter()
                .map(|m| ModelReport {
                    requests: m.requests,
                    errors: m.errors,
                    ttft: lat(&m.ttft),
                    latency: lat(&m.latency),
                    swaps: m.swaps.clone(),
                })
                .collect(),
            events: i.events.iter().cloned().collect(),
        })
    }
}
