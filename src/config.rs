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
    #[serde(rename = "model", default)]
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

/// What a new configuration file starts with.
const HEADER: &str = "# VI0OS configuration. Paths are relative to this file.\n\
listen = \"127.0.0.1:6060\"\n\
ram_budget_gb = 16.0      # warm tier: GGUF files locked in RAM\n\
vram_reserve_gb = 0.6     # left free on top of what other programs use at start\n";

impl ModelConfig {
    pub fn new(name: String, path: PathBuf) -> ModelConfig {
        ModelConfig { name, path, ctx: d_ctx(), slots: d_slots() }
    }
}

impl Config {
    /// The configuration in `path`; one with no models when there is no such file yet.
    pub fn load(path: &Path) -> Result<Config, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let mut c: Config = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        for m in &mut c.models {
            m.path = base.join(&m.path);
        }
        Ok(c)
    }

    /// Adds a model to the file (made if it is not there yet), leaving the rest of it
    /// as it is. `model_path` is written as given: relative to the file, or absolute.
    pub fn append_model(path: &Path, name: &str, model_path: &str) -> Result<(), String> {
        let mut text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => HEADER.to_string(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        if !text.ends_with('\n') {
            text.push('\n');
        }
        // A TOML basic string: the backslashes of a Windows path go in as slashes.
        text += &format!("\n[[model]]\nname = \"{name}\"\npath = \"{}\"\n", model_path.replace('\\', "/"));
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }
}
