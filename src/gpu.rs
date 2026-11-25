//! VRAM readings through NVML. Without NVML the daemon still runs on estimates.
use nvml_wrapper::Nvml;

pub struct Gpu {
    nvml: Option<Nvml>,
    pub name: String,
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct Vram {
    pub used: u64,
    pub total: u64,
}

impl Gpu {
    pub fn open() -> Gpu {
        let nvml = Nvml::init().ok();
        let name = nvml
            .as_ref()
            .and_then(|n| n.device_by_index(0).ok())
            .and_then(|d| d.name().ok())
            .unwrap_or_else(|| "unknown GPU (no NVML)".into());
        Gpu { nvml, name }
    }

    pub fn vram(&self) -> Option<Vram> {
        let info = self.nvml.as_ref()?.device_by_index(0).ok()?.memory_info().ok()?;
        Some(Vram { used: info.used, total: info.total })
    }
}
