#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use alloc::collections::VecDeque;

const LN2: f64 = 0.693_147_180_559_945_3;

pub struct Samples {
    cap: usize,
    vals: VecDeque<f64>,
}

impl Samples {
    pub fn new(capacity: usize) -> Samples {
        let cap = capacity.max(1);
        Samples { cap, vals: VecDeque::new() }
    }

    pub fn push(&mut self, v: f64) {
        while self.vals.len() >= self.cap {
            self.vals.pop_front();
        }
        self.vals.push_back(v);
    }

    pub fn len(&self) -> usize {
        self.vals.len()
    }

    pub fn percentile(&self, p: f64) -> Option<f64> {
        if self.vals.is_empty() {
            return None;
        }
        let p = if p >= 0.0 { if p > 1.0 { 1.0 } else { p } } else { 0.0 };
        let mut v: Vec<f64> = self.vals.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let i = (((v.len() - 1) as f64) * p + 0.5) as usize;
        v.get(i.min(v.len() - 1)).copied()
    }

    pub fn mean(&self) -> Option<f64> {
        if self.vals.is_empty() {
            return None;
        }
        Some(self.vals.iter().sum::<f64>() / self.vals.len() as f64)
    }

    pub fn max(&self) -> Option<f64> {
        self.vals.iter().copied().fold(None, |m, x| match m {
            Some(y) if y >= x => Some(y),
            _ => Some(x),
        })
    }
}

pub struct Rate {
    half_life_s: f64,
    value: f64,
    last_ns: u64,
}

impl Rate {
    pub fn new(half_life_s: f64) -> Rate {
        let half_life_s = if half_life_s > 0.0 { half_life_s } else { 1.0 };
        Rate { half_life_s, value: 0.0, last_ns: 0 }
    }

    pub fn event(&mut self, now_ns: u64) {
        self.value = self.per_second(now_ns) + LN2 / self.half_life_s;
        self.last_ns = self.last_ns.max(now_ns);
    }

    pub fn per_second(&self, now_ns: u64) -> f64 {
        let dt = now_ns.saturating_sub(self.last_ns) as f64 / 1e9;
        self.value * crate::mathf::exp(-LN2 * dt / self.half_life_s)
    }
}

pub struct EventLog {
    cap: usize,
    next: u64,
    events: VecDeque<(u64, u64, String)>,
}

impl EventLog {
    pub fn new(capacity: usize) -> EventLog {
        EventLog { cap: capacity.max(1), next: 1, events: VecDeque::new() }
    }

    pub fn push(&mut self, now_ns: u64, msg: &str) -> u64 {
        while self.events.len() >= self.cap {
            self.events.pop_front();
        }
        let seq = self.next;
        self.next += 1;
        self.events.push_back((seq, now_ns, msg.to_string()));
        seq
    }

    pub fn lines(&self) -> Vec<String> {
        self.events
            .iter()
            .map(|(_, ns, m)| format!("[{:8.2}s] {}", *ns as f64 / 1e9, m))
            .collect()
    }

    pub fn since(&self, seq: u64) -> Vec<(u64, String)> {
        self.events.iter().filter(|e| e.0 > seq).map(|e| (e.0, e.2.clone())).collect()
    }

    pub fn last(&self) -> Option<u64> {
        self.events.back().map(|e| e.0)
    }
}

pub fn fmt_bytes(bytes: u64) -> String {
    const K: f64 = 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{} B", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KiB", b / K)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.2} MiB", b / (K * K))
    } else {
        format!("{:.2} GiB", b / (K * K * K))
    }
}

pub fn fmt_ms(ms: f64) -> String {
    if !(ms >= 10.0) {
        format!("{:.2} ms", ms)
    } else if ms < 1000.0 {
        format!("{:.0} ms", ms)
    } else if ms < 60_000.0 {
        format!("{:.2} s", ms / 1000.0)
    } else {
        let s = (ms / 1000.0) as u64;
        format!("{}m {:02}s", s / 60, s % 60)
    }
}
