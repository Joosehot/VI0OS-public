//! A model worker is a `vi0os worker` child process (our own engine, one model). One task owns each worker's
//! whole life (spawn, health-wait, serve, exit) and reports to the scheduler.
use crate::config::ModelConfig;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};

pub enum WorkerEvent {
    /// `/health` answered 200: the weights are in VRAM.
    Ready { port: u16, took: Duration },
    /// Never became ready: spawn error, early exit or timeout.
    Failed { reason: String },
    /// The process is gone. `killed` holds how long the kill took.
    Exited { reason: String, killed: Option<Duration> },
}

pub type Report = mpsc::UnboundedSender<(usize, u64, WorkerEvent)>;

pub struct Spec {
    pub model: ModelConfig,
    pub log: PathBuf,
}

/// Starts a worker; dropping or sending on the returned sender kills it.
pub fn start(spec: Spec, index: usize, gen: u64, report: Report) -> oneshot::Sender<()> {
    let (kill_tx, kill_rx) = oneshot::channel();
    tokio::spawn(run(spec, index, gen, report, kill_rx));
    kill_tx
}

async fn run(spec: Spec, index: usize, gen: u64, report: Report, mut kill: oneshot::Receiver<()>) {
    let send = |e| {
        let _ = report.send((index, gen, e));
    };
    let started = Instant::now();
    let port = match free_port() {
        Ok(p) => p,
        Err(e) => return send(WorkerEvent::Failed { reason: e }),
    };
    let mut child = match spawn(&spec, port) {
        Ok(c) => c,
        Err(e) => return send(WorkerEvent::Failed { reason: e }),
    };
    let http = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/health");
    let deadline = started + Duration::from_secs(180);
    loop {
        tokio::select! {
            status = child.wait() => {
                let why = format!("exited during load ({}): {}", status_text(status), tail(&spec.log));
                return send(WorkerEvent::Failed { reason: why });
            }
            _ = &mut kill => {
                let _ = child.kill().await;
                return send(WorkerEvent::Exited { reason: "killed while loading".into(), killed: Some(started.elapsed()) });
            }
            ok = health(&http, &url) => if ok { break },
        }
        if Instant::now() > deadline {
            let _ = child.kill().await;
            return send(WorkerEvent::Failed { reason: format!("not ready after 180 s: {}", tail(&spec.log)) });
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    send(WorkerEvent::Ready { port, took: started.elapsed() });
    tokio::select! {
        status = child.wait() => send(WorkerEvent::Exited {
            reason: format!("crashed ({}): {}", status_text(status), tail(&spec.log)),
            killed: None,
        }),
        _ = kill => {
            let t = Instant::now();
            let _ = child.kill().await;
            send(WorkerEvent::Exited { reason: "evicted".into(), killed: Some(t.elapsed()) });
        }
    }
}

async fn health(http: &reqwest::Client, url: &str) -> bool {
    match http.get(url).timeout(Duration::from_millis(500)).send().await {
        Ok(r) => r.status().is_success(),
        Err(_) => false,
    }
}

fn spawn(spec: &Spec, port: u16) -> Result<Child, String> {
    let m = &spec.model;
    let log = std::fs::File::create(&spec.log).map_err(|e| format!("{}: {e}", spec.log.display()))?;
    let err = log.try_clone().map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&exe);
    cmd.arg("worker").arg("--model").arg(&m.path)
        .args(["--ctx", &m.ctx.to_string(), "--port", &port.to_string(), "--name", &m.name])
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(err)
        .kill_on_drop(true);
    let child = cmd.spawn().map_err(|e| format!("spawn {}: {e}", exe.display()))?;
    jobs::adopt(&child);
    Ok(child)
}

fn free_port() -> Result<u16, String> {
    let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    Ok(l.local_addr().map_err(|e| e.to_string())?.port())
}

fn status_text(s: std::io::Result<std::process::ExitStatus>) -> String {
    match s {
        Ok(s) => match s.code() {
            Some(c) => format!("code {c:#x}"),
            None => "signal".into(),
        },
        Err(e) => e.to_string(),
    }
}

/// The last lines of a worker log, for error reports.
pub fn tail(path: &Path) -> String {
    let text = std::fs::read(path).unwrap_or_default();
    let start = text.len().saturating_sub(4096);
    let text = String::from_utf8_lossy(&text[start..]);
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    lines[lines.len().saturating_sub(4)..].join(" | ")
}

/// Workers join a kill-on-close job object, so they die with the daemon.
#[cfg(windows)]
mod jobs {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::*;

    static JOB: OnceLock<usize> = OnceLock::new();

    pub fn adopt(child: &tokio::process::Child) {
        let job = *JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of_val(&info) as u32,
            );
            job as usize
        });
        if let Some(h) = child.raw_handle() {
            unsafe { AssignProcessToJobObject(job as _, h as _) };
        }
    }
}

#[cfg(not(windows))]
mod jobs {
    pub fn adopt(_child: &tokio::process::Child) {}
}
