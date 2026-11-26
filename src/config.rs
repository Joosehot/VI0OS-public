use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Clone)]
pub struct Config {
    #[serde(default = "d_listen")]
    pub listen: String,
    #[serde(default = "d_ram")]
    pub ram_budget_gb: f64,
    #[serde(default = "d_reserve")]
    pub vram_reserve_gb: f64,
    #[serde(default = "d_queue")]
    pub max_queue: usize,
    #[serde(default = "d_timeout")]
    pub request_timeout_s: u64,
    /// Baseline mode: one model in VRAM, no RAM tier, FIFO. Set by `--naive`.
    #[serde(default)]
    pub naive: bool,
    #[serde(rename = "model")]
    pub models: Vec<ModelConfig>,
}

#[derive(Deserialize, Clone)]
pub struct ModelConfig {
    pub name: String,
    pub path: PathBuf,
    /// KV-cache positions (prompt + answer).
    #[serde(default = "d_ctx")]
    pub ctx: u32,
    /// Requests the worker serves at once (decoded together in one batch).
    #[serde(default = "d_slots")]
    pub slots: u32,
}

fn d_listen() -> String { "127.0.0.1:6060".into() }
fn d_ram() -> f64 { 16.0 }
fn d_reserve() -> f64 { 0.6 }
fn d_queue() -> usize { 1024 }
fn d_timeout() -> u64 { 300 }
fn d_ctx() -> u32 { 4096 }
fn d_slots() -> u32 { 32 }

impl Config {
    pub fn load(path: &Path) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut c: Config = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        for m in &mut c.models {
            m.path = base.join(&m.path);
        }
        if c.models.is_empty() {
            return Err("no [[model]] entries".into());
        }
        Ok(c)
    }
}
