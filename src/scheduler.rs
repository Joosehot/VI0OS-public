//! The scheduler: one actor that owns every model's state, the request queue,
//! and the decisions about what lives in VRAM and in RAM.
use crate::config::{Config, ModelConfig};
use crate::gpu::{Gpu, Vram};
use crate::metrics::Metrics;
use crate::warm::{self, Pinned};
use crate::worker::{self, WorkerEvent};
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

const GB: f64 = (1u64 << 30) as f64;
/// Demand estimate half-life.
const HALF_LIFE_S: f64 = 30.0;
/// A newcomer may drain busy models once its oldest job has waited this long.
const PREEMPT_AFTER_S: f64 = 2.0;
const PRIORITY_STEP_S: f64 = 10.0;
const TENANT_PENALTY_S: f64 = 5.0;
const MAX_FAILURES: u32 = 3;

pub struct Job {
    pub model: usize,
    /// 0 low, 1 normal, 2 high.
    pub priority: u8,
    pub tenant: String,
    pub reply: oneshot::Sender<Result<Lease, Refusal>>,
}

#[derive(Debug)]
pub struct Refusal {
    pub status: u16,
    pub message: String,
}

/// The right to send one request to a worker. Dropping it frees the slot.
pub struct Lease {
    pub port: u16,
    _guard: Guard,
}

struct Guard {
    tx: mpsc::UnboundedSender<Msg>,
    model: usize,
    gen: u64,
    tenant: String,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let tenant = std::mem::take(&mut self.tenant);
        let _ = self.tx.send(Msg::Done { model: self.model, gen: self.gen, tenant });
    }
}

pub enum Msg {
    Submit(Job),
    Done { model: usize, gen: u64, tenant: String },
    Warmed { model: usize, result: Result<Pinned, String>, took: Duration },
    Snapshot(oneshot::Sender<State>),
    /// Take a model out of VRAM: what happens, or why nothing does.
    Unload { model: usize, reply: oneshot::Sender<Result<String, String>> },
    /// Forget a model's failures, so it is tried again.
    Retry(usize),
    /// A new model; the reply is its index.
    Add { cfg: ModelConfig, reply: oneshot::Sender<usize> },
}

#[derive(Clone)]
pub struct Handle {
    tx: mpsc::UnboundedSender<Msg>,
}

impl Handle {
    pub async fn submit(&self, model: usize, priority: u8, tenant: String) -> Result<Lease, Refusal> {
        let (reply, rx) = oneshot::channel();
        let gone = || Refusal { status: 503, message: "scheduler unavailable".into() };
        self.tx.send(Msg::Submit(Job { model, priority, tenant, reply })).map_err(|_| gone())?;
        rx.await.map_err(|_| gone())?
    }

    pub async fn unload(&self, model: usize) -> Result<String, String> {
        let (reply, rx) = oneshot::channel();
        let gone = || "the scheduler is not running".to_string();
        self.tx.send(Msg::Unload { model, reply }).map_err(|_| gone())?;
        rx.await.map_err(|_| gone())?
    }

    pub fn retry(&self, model: usize) {
        let _ = self.tx.send(Msg::Retry(model));
    }

    pub async fn add(&self, cfg: ModelConfig) -> Option<usize> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::Add { cfg, reply }).ok()?;
        rx.await.ok()
    }

    pub async fn snapshot(&self) -> Option<State> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Msg::Snapshot(tx)).ok()?;
        rx.await.ok()
    }
}

enum GpuState {
    Off,
    Loading { kill: oneshot::Sender<()>, vram_before: Option<u64>, from_ram: bool },
    Ready { gen: u64, port: u16, kill: oneshot::Sender<()> },
    Stopping,
}

struct Model {
    cfg: ModelConfig,
    file_bytes: u64,
    footprint: u64,
    measured: bool,
    gpu: GpuState,
    gen: u64,
    inflight: u32,
    draining: bool,
    pinned: Option<Pinned>,
    warming: bool,
    rate: f64,
    rate_at: Instant,
    last_used: Instant,
    failures: u32,
    retry_at: Instant,
    failed: Option<String>,
    /// Last measured load time in seconds: [from disk, from RAM].
    load_s: [Option<f64>; 2],
}

impl Model {
    /// A model that is on disk only, and a note when its file could not be read.
    fn new(cfg: ModelConfig, now: Instant) -> (Model, Option<String>) {
        let file_bytes = std::fs::metadata(&cfg.path).map(|md| md.len()).unwrap_or(0);
        let (footprint, note) = match crate::gguf::footprint(&cfg.path, file_bytes, cfg.ctx as u64) {
            Ok(f) => (f, None),
            Err(e) => (file_bytes + file_bytes / 4 + (600 << 20), Some(format!("{}: {e}; footprint guessed", cfg.name))),
        };
        let model = Model {
            failed: (file_bytes == 0).then(|| format!("{} not found", cfg.path.display())),
            cfg,
            file_bytes,
            footprint,
            measured: false,
            gpu: GpuState::Off,
            gen: 0,
            inflight: 0,
            draining: false,
            pinned: None,
            warming: false,
            rate: 0.0,
            rate_at: now,
            last_used: now,
            failures: 0,
            retry_at: now,
            load_s: [None, None],
        };
        (model, note)
    }

    fn rate(&self, now: Instant) -> f64 {
        self.rate * decay(now - self.rate_at)
    }

    fn arrive(&mut self, now: Instant) {
        self.rate = self.rate(now) + std::f64::consts::LN_2 / HALF_LIFE_S;
        self.rate_at = now;
    }

    /// Seconds to bring this model back into VRAM from where it is on the host.
    fn reload_cost(&self) -> f64 {
        let gb = self.file_bytes as f64 / GB;
        if self.pinned.is_some() {
            self.load_s[1].unwrap_or(1.0 + gb / 6.0)
        } else {
            self.load_s[0].unwrap_or(1.0 + gb / 1.5)
        }
    }

    /// Expected seconds lost per second if this model leaves VRAM.
    fn keep(&self, now: Instant) -> f64 {
        self.rate(now) * self.reload_cost()
    }

    fn hot(&self) -> bool {
        !matches!(self.gpu, GpuState::Off)
    }
}

fn decay(dt: Duration) -> f64 {
    (-dt.as_secs_f64() * std::f64::consts::LN_2 / HALF_LIFE_S).exp()
}

struct Pending {
    job: Job,
    since: Instant,
}

pub struct Scheduler {
    cfg: Config,
    models: Vec<Model>,
    queue: Vec<Pending>,
    running: HashMap<String, u32>,
    vram_budget: u64,
    ram_budget: u64,
    gpu: Gpu,
    metrics: Arc<Metrics>,
    tx: mpsc::UnboundedSender<Msg>,
    wtx: worker::Report,
    log_dir: PathBuf,
}

#[derive(Serialize)]
pub struct State {
    pub gpu: String,
    pub vram: Option<Vram>,
    pub vram_budget: u64,
    pub ram_budget: u64,
    pub ram_pinned: u64,
    pub queued: usize,
    pub naive: bool,
    pub models: Vec<ModelState>,
}

#[derive(Serialize)]
pub struct ModelState {
    pub name: String,
    pub tier: &'static str,
    pub state: &'static str,
    pub file_bytes: u64,
    pub footprint: u64,
    pub measured: bool,
    pub inflight: u32,
    pub slots: u32,
    pub queued: usize,
    pub rate: f64,
    pub keep: f64,
    pub load_disk_s: Option<f64>,
    pub load_ram_s: Option<f64>,
    pub error: Option<String>,
}

impl Scheduler {
    pub fn start(cfg: Config, metrics: Arc<Metrics>, log_dir: PathBuf) -> Handle {
        let (tx, rx) = mpsc::unbounded_channel();
        let (wtx, wrx) = mpsc::unbounded_channel();
        let gpu = Gpu::open();
        let now = Instant::now();
        let reserve = (cfg.vram_reserve_gb * GB) as u64;
        let vram_budget = match gpu.vram() {
            Some(v) => v.total.saturating_sub(v.used).saturating_sub(reserve),
            None => (8.0 * GB) as u64,
        };
        let ram_budget = if cfg.naive { 0 } else { (cfg.ram_budget_gb * GB) as u64 };
        warm::reserve(ram_budget);
        let mut notes = Vec::new();
        let models: Vec<Model> = cfg
            .models
            .iter()
            .map(|m| {
                let (model, note) = Model::new(m.clone(), now);
                notes.extend(note);
                model
            })
            .collect();
        let s = Scheduler {
            cfg,
            models,
            queue: Vec::new(),
            running: HashMap::new(),
            vram_budget,
            ram_budget,
            gpu,
            metrics,
            tx: tx.clone(),
            wtx,
            log_dir,
        };
        for n in notes {
            s.metrics.event(n);
        }
        s.metrics.event(format!(
            "start on {}: VRAM budget {:.2} GB, RAM budget {:.1} GB{}",
            s.gpu.name,
            vram_budget as f64 / GB,
            ram_budget as f64 / GB,
            if s.cfg.naive { ", NAIVE baseline" } else { "" }
        ));
        tokio::spawn(s.run(rx, wrx));
        Handle { tx }
    }

    async fn run(
        mut self,
        mut rx: mpsc::UnboundedReceiver<Msg>,
        mut wrx: mpsc::UnboundedReceiver<(usize, u64, WorkerEvent)>,
    ) {
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        loop {
            tokio::select! {
                Some(m) = rx.recv() => self.on_msg(m),
                Some((i, gen, e)) = wrx.recv() => self.on_worker(i, gen, e),
                _ = tick.tick() => self.on_tick(),
            }
            self.pump();
        }
    }

    fn on_msg(&mut self, msg: Msg) {
        let now = Instant::now();
        match msg {
            Msg::Submit(job) => {
                let m = &mut self.models[job.model];
                if let Some(why) = &m.failed {
                    let message = format!("{} cannot run: {why}", m.cfg.name);
                    let _ = job.reply.send(Err(Refusal { status: 503, message }));
                } else if self.queue.len() >= self.cfg.max_queue {
                    let message = format!("queue full ({} waiting)", self.queue.len());
                    let _ = job.reply.send(Err(Refusal { status: 429, message }));
                } else {
                    m.arrive(now);
                    self.queue.push(Pending { job, since: now });
                }
            }
            Msg::Done { model, gen, tenant } => {
                if let Some(n) = self.running.get_mut(&tenant) {
                    *n = n.saturating_sub(1);
                    if *n == 0 {
                        self.running.remove(&tenant);
                    }
                }
                let m = &mut self.models[model];
                if m.gen == gen && m.inflight > 0 {
                    m.inflight -= 1;
                    m.last_used = now;
                }
            }
            Msg::Warmed { model, result, took } => {
                let m = &mut self.models[model];
                m.warming = false;
                match result {
                    Ok(p) => {
                        let gb = p.bytes as f64 / GB;
                        self.metrics.event(format!(
                            "warm {}: {gb:.2} GB disk→RAM in {:.2}s ({:.1} GB/s, {})",
                            m.cfg.name,
                            took.as_secs_f64(),
                            gb / took.as_secs_f64().max(1e-3),
                            if p.locked { "locked" } else { "touched, not locked" }
                        ));
                        m.pinned = Some(p);
                    }
                    Err(e) => self.metrics.event(format!("warm {} failed: {e}", m.cfg.name)),
                }
            }
            Msg::Snapshot(reply) => {
                let _ = reply.send(self.state());
            }
            Msg::Unload { model, reply } => {
                let m = &mut self.models[model];
                let name = m.cfg.name.clone();
                let answer = match (&m.gpu, m.inflight) {
                    (GpuState::Off, _) => Err(format!("{name} is not in VRAM")),
                    (GpuState::Stopping, _) => Ok(format!("{name} is already leaving VRAM")),
                    (GpuState::Loading { .. }, _) => Ok(format!("{name} was still loading; the load is stopped")),
                    (GpuState::Ready { .. }, 0) => Ok(format!("{name} leaves VRAM")),
                    (GpuState::Ready { .. }, n) => Ok(format!("{name} is answering {n} request(s); it leaves VRAM when they are done")),
                };
                if matches!(m.gpu, GpuState::Loading { .. }) {
                    if let GpuState::Loading { kill, .. } = std::mem::replace(&mut m.gpu, GpuState::Stopping) {
                        let _ = kill.send(());
                    }
                    self.metrics.event(format!("stop loading {name} (unloaded by the user)"));
                } else if matches!(m.gpu, GpuState::Ready { .. }) && m.inflight == 0 {
                    self.stop(model, "unloaded by the user".into());
                } else if matches!(m.gpu, GpuState::Ready { .. }) {
                    m.draining = true;
                    self.metrics.event(format!("drain {name} (unloaded by the user)"));
                }
                let _ = reply.send(answer);
            }
            Msg::Retry(model) => {
                let m = &mut self.models[model];
                let on_disk = std::fs::metadata(&m.cfg.path).map(|md| md.len()).unwrap_or(0);
                if on_disk != m.file_bytes {
                    // The file came back, went or changed: what it needs is worked out again.
                    m.file_bytes = on_disk;
                    m.measured = false;
                    if let Ok(f) = crate::gguf::footprint(&m.cfg.path, on_disk, m.cfg.ctx as u64) {
                        m.footprint = f;
                    }
                }
                if on_disk == 0 {
                    m.failed = Some(format!("{} not found", m.cfg.path.display()));
                } else if m.failed.take().is_some() {
                    m.failures = 0;
                    m.retry_at = now;
                    self.metrics.event(format!("{} is tried again (asked by the user)", m.cfg.name));
                }
            }
            Msg::Add { cfg, reply } => {
                let (m, note) = Model::new(cfg, now);
                self.metrics.event(format!("add {} ({:.2} GB)", m.cfg.name, m.file_bytes as f64 / GB));
                if let Some(n) = note {
                    self.metrics.event(n);
                }
                self.models.push(m);
                let _ = reply.send(self.models.len() - 1);
            }
        }
    }

    fn on_worker(&mut self, i: usize, gen: u64, e: WorkerEvent) {
        if self.models[i].gen != gen {
            return;
        }
        let now = Instant::now();
        let vram_now = self.gpu.vram().map(|v| v.used);
        let m = &mut self.models[i];
        match e {
            WorkerEvent::Ready { port, took } => {
                let GpuState::Loading { vram_before, from_ram, .. } = &m.gpu else { return };
                let (vram_before, from_ram) = (*vram_before, *from_ram);
                let GpuState::Loading { kill, .. } = std::mem::replace(&mut m.gpu, GpuState::Off) else {
                    return;
                };
                m.gpu = GpuState::Ready { gen, port, kill };
                m.failures = 0;
                m.last_used = now;
                if let (Some(a), Some(b)) = (vram_before, vram_now) {
                    let delta = b.saturating_sub(a);
                    if delta > 256 << 20 {
                        m.footprint = delta;
                        m.measured = true;
                    }
                }
                let s = took.as_secs_f64();
                m.load_s[from_ram as usize] = Some(s);
                let kind = if from_ram { "ram→vram" } else { "disk→vram" };
                self.metrics.swap(i, kind, s * 1e3);
                self.metrics.event(format!(
                    "ready {} {kind} in {s:.2}s, uses {:.2} GB VRAM{}",
                    m.cfg.name,
                    m.footprint as f64 / GB,
                    if m.measured { " (measured)" } else { " (estimated)" }
                ));
            }
            WorkerEvent::Failed { reason } => {
                m.gpu = GpuState::Off;
                m.draining = false;
                m.failures += 1;
                if !m.measured {
                    m.footprint += m.footprint / 4;
                }
                self.metrics.event(format!("load {} failed ({}/{MAX_FAILURES}): {reason}", m.cfg.name, m.failures));
                self.after_failure(i, reason, now);
            }
            WorkerEvent::Exited { reason, killed } => {
                let was_ready = matches!(m.gpu, GpuState::Ready { .. });
                m.gpu = GpuState::Off;
                m.draining = false;
                m.inflight = 0;
                match killed {
                    Some(t) => {
                        self.metrics.swap(i, "evict", t.as_secs_f64() * 1e3);
                        self.metrics.event(format!("{} out of VRAM in {:.0} ms ({reason})", m.cfg.name, t.as_secs_f64() * 1e3));
                    }
                    None if was_ready => {
                        m.failures += 1;
                        self.metrics.event(format!("{} {reason}", m.cfg.name));
                        self.after_failure(i, reason, now);
                    }
                    None => {}
                }
            }
        }
    }

    fn after_failure(&mut self, i: usize, reason: String, now: Instant) {
        let m = &mut self.models[i];
        if m.failures >= MAX_FAILURES {
            m.failed = Some(reason);
            let message = format!("model {} failed {MAX_FAILURES} times; see logs/{}.log", m.cfg.name, m.cfg.name);
            self.refuse_model(i, 503, &message);
        } else {
            m.retry_at = now + Duration::from_secs(1 << (m.failures - 1));
        }
    }

    fn refuse_model(&mut self, i: usize, status: u16, message: &str) {
        let (out, keep): (Vec<_>, Vec<_>) = self.queue.drain(..).partition(|p| p.job.model == i);
        self.queue = keep;
        for p in out {
            let _ = p.job.reply.send(Err(Refusal { status, message: message.to_string() }));
        }
    }

    fn on_tick(&mut self) {
        let timeout = Duration::from_secs(self.cfg.request_timeout_s);
        let now = Instant::now();
        let (late, keep): (Vec<_>, Vec<_>) = self.queue.drain(..).partition(|p| now - p.since > timeout);
        self.queue = keep;
        for p in late {
            let message = format!("waited over {} s for {}", timeout.as_secs(), self.models[p.job.model].cfg.name);
            let _ = p.job.reply.send(Err(Refusal { status: 504, message }));
        }
    }

    fn score(&self, p: &Pending, now: Instant) -> f64 {
        let running = self.running.get(&p.job.tenant).copied().unwrap_or(0) as f64;
        (now - p.since).as_secs_f64() + PRIORITY_STEP_S * p.job.priority as f64 - TENANT_PENALTY_S * running
    }

    fn pump(&mut self) {
        self.queue.retain(|p| !p.job.reply.is_closed());
        self.dispatch();
        self.place();
        self.warm();
    }

    /// Gives free worker slots to the best waiting jobs.
    fn dispatch(&mut self) {
        loop {
            let now = Instant::now();
            let mut best: Option<(usize, f64)> = None;
            for (qi, p) in self.queue.iter().enumerate() {
                let m = &self.models[p.job.model];
                if !matches!(m.gpu, GpuState::Ready { .. }) || m.draining || m.inflight >= m.cfg.slots {
                    continue;
                }
                if self.cfg.naive {
                    best = Some((qi, 0.0));
                    break;
                }
                let s = self.score(p, now);
                if best.map_or(true, |(_, b)| s > b) {
                    best = Some((qi, s));
                }
            }
            let Some((qi, _)) = best else { return };
            let p = self.queue.remove(qi);
            let m = &mut self.models[p.job.model];
            let GpuState::Ready { gen, port, .. } = m.gpu else { continue };
            m.inflight += 1;
            m.last_used = now;
            *self.running.entry(p.job.tenant.clone()).or_default() += 1;
            let guard = Guard { tx: self.tx.clone(), model: p.job.model, gen, tenant: p.job.tenant.clone() };
            let _ = p.job.reply.send(Ok(Lease { port, _guard: guard }));
        }
    }

    /// Brings the most wanted non-resident model into VRAM, evicting if needed.
    fn place(&mut self) {
        let now = Instant::now();
        for i in 0..self.models.len() {
            let m = &self.models[i];
            if m.draining && m.inflight == 0 && matches!(m.gpu, GpuState::Ready { .. }) {
                self.stop(i, "drained".into());
            }
        }
        if self.models.iter().any(|m| m.draining || matches!(m.gpu, GpuState::Loading { .. } | GpuState::Stopping)) {
            return;
        }
        // The model whose waiting jobs matter most.
        let mut want: HashMap<usize, (f64, f64, u8, usize)> = HashMap::new(); // score, oldest wait, max prio, count
        for (qi, p) in self.queue.iter().enumerate() {
            let m = &self.models[p.job.model];
            if m.hot() || m.failed.is_some() || m.retry_at > now {
                continue;
            }
            // Naive: the model of the oldest job (FIFO). Otherwise: the sum of its jobs' scores.
            let s = if self.cfg.naive { 1e9 - qi as f64 } else { self.score(p, now).max(0.1) };
            let w = want.entry(p.job.model).or_insert((0.0, 0.0, 0, 0));
            w.0 = if self.cfg.naive { w.0.max(s) } else { w.0 + s };
            w.1 = w.1.max((now - p.since).as_secs_f64());
            w.2 = w.2.max(p.job.priority);
            w.3 += 1;
        }
        let Some((&i, &(_, oldest, prio, waiting))) =
            want.iter().max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
        else {
            return;
        };
        let need = self.models[i].footprint;
        if need > self.vram_budget {
            let message = format!(
                "{} needs {:.2} GB VRAM, the budget is {:.2} GB",
                self.models[i].cfg.name,
                need as f64 / GB,
                self.vram_budget as f64 / GB
            );
            self.metrics.event(message.clone());
            self.models[i].failed = Some(message.clone());
            return self.refuse_model(i, 503, &message);
        }
        let used: u64 = self.models.iter().filter(|m| m.hot()).map(|m| m.footprint).sum();
        let free = self.vram_budget.saturating_sub(used);
        let resident: Vec<usize> = (0..self.models.len())
            .filter(|&j| matches!(self.models[j].gpu, GpuState::Ready { .. }))
            .collect();

        if self.cfg.naive {
            match resident.first() {
                None => self.load(i, need, free, waiting),
                Some(&j) if self.models[j].inflight == 0 => self.stop(j, format!("naive: one model at a time, {} waiting", self.models[i].cfg.name)),
                Some(&j) => self.models[j].draining = true,
            }
            return;
        }
        if need <= free {
            return self.load(i, need, free, waiting);
        }
        let queued = |j: usize| self.queue.iter().any(|p| p.job.model == j);
        let mut victims: Vec<usize> = resident.iter().copied().filter(|&j| self.models[j].inflight == 0 && !queued(j)).collect();
        let by_keep = |v: &mut Vec<usize>, s: &Scheduler| {
            v.sort_by(|&a, &b| {
                let (ma, mb) = (&s.models[a], &s.models[b]);
                ma.keep(now).total_cmp(&mb.keep(now)).then(ma.last_used.cmp(&mb.last_used))
            })
        };
        let pick = |v: &[usize], s: &Scheduler| -> Option<Vec<usize>> {
            let mut got = free;
            let mut out = Vec::new();
            for &j in v {
                if got >= need {
                    break;
                }
                got += s.models[j].footprint;
                out.push(j);
            }
            (got >= need).then_some(out)
        };
        by_keep(&mut victims, self);
        let (chosen, drain) = match pick(&victims, self) {
            Some(c) => (c, false),
            None if oldest > PREEMPT_AFTER_S || prio >= 2 => {
                let mut all = resident.clone();
                by_keep(&mut all, self);
                match pick(&all, self) {
                    Some(c) => (c, true),
                    None => return,
                }
            }
            None => return,
        };
        let newcomer = self.models[i].cfg.name.clone();
        for j in chosen {
            let m = &self.models[j];
            let why = format!(
                "idle {:.1}s, rate {:.3}/s, reload {:.2}s from {}, keep {:.3}) to fit {newcomer} (needs {:.2} GB, free {:.2} GB, {waiting} waiting",
                (now - m.last_used).as_secs_f64(),
                m.rate(now),
                m.reload_cost(),
                if m.pinned.is_some() { "RAM" } else { "disk" },
                m.keep(now),
                need as f64 / GB,
                free as f64 / GB,
            );
            if drain && m.inflight > 0 {
                self.metrics.event(format!("drain {} ({why}, oldest {oldest:.1}s)", m.cfg.name));
                self.models[j].draining = true;
            } else {
                self.stop(j, why);
            }
        }
    }

    fn load(&mut self, i: usize, need: u64, free: u64, waiting: usize) {
        let vram_before = self.gpu.vram().map(|v| v.used);
        let m = &mut self.models[i];
        m.gen += 1;
        let from_ram = m.pinned.is_some();
        let spec = worker::Spec { model: m.cfg.clone(), log: self.log_dir.join(format!("{}.log", m.cfg.name)) };
        let kill = worker::start(spec, i, m.gen, self.wtx.clone());
        m.gpu = GpuState::Loading { kill, vram_before, from_ram };
        self.metrics.event(format!(
            "load {} from {} (needs {:.2} GB, free {:.2} GB, {waiting} waiting)",
            m.cfg.name,
            if from_ram { "RAM" } else { "disk" },
            need as f64 / GB,
            free as f64 / GB
        ));
    }

    fn stop(&mut self, i: usize, why: String) {
        let m = &mut self.models[i];
        if let GpuState::Ready { kill, .. } = std::mem::replace(&mut m.gpu, GpuState::Stopping) {
            let _ = kill.send(());
            self.metrics.event(format!("evict {} ({why})", m.cfg.name));
        }
    }

    /// Keeps the RAM tier filled with the models most likely to be loaded next.
    fn warm(&mut self) {
        if self.ram_budget == 0 || self.models.iter().any(|m| m.warming) {
            return;
        }
        let now = Instant::now();
        let disk_load = self.models.iter().any(|m| matches!(m.gpu, GpuState::Loading { from_ram: false, .. }));
        let queued = |j: usize| self.queue.iter().any(|p| p.job.model == j);
        let mut order: Vec<usize> = (0..self.models.len()).filter(|&j| self.models[j].failed.is_none()).collect();
        let rank = |j: usize| {
            let m = &self.models[j];
            let urgent = matches!(m.gpu, GpuState::Loading { .. }) || (queued(j) && !m.hot());
            (urgent, m.rate(now) * m.load_s[0].unwrap_or(1.0 + m.file_bytes as f64 / GB / 1.5))
        };
        order.sort_by(|&a, &b| {
            let (ra, rb) = (rank(a), rank(b));
            rb.0.cmp(&ra.0).then(rb.1.total_cmp(&ra.1))
        });
        let mut left = self.ram_budget;
        let mut wanted = vec![false; self.models.len()];
        for j in order {
            if self.models[j].file_bytes <= left {
                left -= self.models[j].file_bytes;
                wanted[j] = true;
            }
        }
        for j in 0..self.models.len() {
            if !wanted[j] && self.models[j].pinned.take().is_some() {
                self.metrics.event(format!("unpin {} from RAM (lower demand, budget full)", self.models[j].cfg.name));
            }
        }
        if disk_load {
            return;
        }
        if let Some(j) = (0..self.models.len()).find(|&j| wanted[j] && self.models[j].pinned.is_none()) {
            let m = &mut self.models[j];
            m.warming = true;
            let path = m.cfg.path.clone();
            let tx = self.tx.clone();
            tokio::task::spawn_blocking(move || {
                let t = Instant::now();
                let result = warm::pin(&path);
                let _ = tx.send(Msg::Warmed { model: j, result, took: t.elapsed() });
            });
        }
    }

    fn state(&self) -> State {
        let now = Instant::now();
        State {
            gpu: self.gpu.name.clone(),
            vram: self.gpu.vram(),
            vram_budget: self.vram_budget,
            ram_budget: self.ram_budget,
            ram_pinned: self.models.iter().filter_map(|m| m.pinned.as_ref()).map(|p| p.bytes).sum(),
            queued: self.queue.len(),
            naive: self.cfg.naive,
            models: self
                .models
                .iter()
                .enumerate()
                .map(|(j, m)| ModelState {
                    name: m.cfg.name.clone(),
                    tier: match (&m.pinned, m.warming) {
                        (Some(_), _) => "ram",
                        (None, true) => "→ram",
                        _ => "disk",
                    },
                    state: match (&m.gpu, &m.failed) {
                        (_, Some(_)) => "failed",
                        (GpuState::Off, _) => "off",
                        (GpuState::Loading { .. }, _) => "loading",
                        (GpuState::Ready { .. }, _) if m.draining => "draining",
                        (GpuState::Ready { .. }, _) if m.inflight > 0 => "running",
                        (GpuState::Ready { .. }, _) => "ready",
                        (GpuState::Stopping, _) => "stopping",
                    },
                    file_bytes: m.file_bytes,
                    footprint: m.footprint,
                    measured: m.measured,
                    inflight: m.inflight,
                    slots: m.cfg.slots,
                    queued: self.queue.iter().filter(|p| p.job.model == j).count(),
                    rate: m.rate(now),
                    keep: m.keep(now),
                    load_disk_s: m.load_s[0],
                    load_ram_s: m.load_s[1],
                    error: m.failed.clone(),
                })
                .collect(),
        }
    }
}
