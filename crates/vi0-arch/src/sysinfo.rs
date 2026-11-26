//! The two commands the host sends before GSP-RM finishes starting: GSP_SET_SYSTEM_INFO
//! (`GspSystemInfo`, as nouveau's `r535_gsp_set_system_info` fills it) and SET_REGISTRY
//! (`PACKED_REGISTRY_TABLE`, as `r535_gsp_rpc_set_registry` / `build_registry` pack it).
//! Layouts from nouveau `nvrm/gsp.h` (535.113.01). These are the parameter bytes for
//! `crate::rpc::encode`.

use alloc::vec::Vec;

/// What the host knows of the card on its PCI bus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Machine {
    pub bar0: u64,
    pub bar0_len: u64,
    pub bar1: u64,
    pub bar1_len: u64,
    pub bar3: u64,
    pub bar3_len: u64,
    pub vendor: u16,
    pub device: u16,
    pub sub_vendor: u16,
    pub sub_device: u16,
    pub revision: u8,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
}

/// The size of `GspSystemInfo`, with natural C alignment.
pub const SYSTEM_INFO_LEN: usize = 664;
pub const GPU_PHYS_ADDR: usize = 0;
pub const GPU_PHYS_FB_ADDR: usize = 8;
pub const GPU_PHYS_INST_ADDR: usize = 16;
pub const NV_DOMAIN_BUS_DEVICE_FUNC: usize = 24;
pub const SIM_ACCESS_BUF_PHYS_ADDR: usize = 32;
pub const PCIE_ATOMICS_OP_MASK: usize = 40;
pub const CONSOLE_MEM_SIZE: usize = 48;
pub const MAX_USER_VA: usize = 56;
pub const PCI_CONFIG_MIRROR_BASE: usize = 64;
pub const PCI_CONFIG_MIRROR_SIZE: usize = 68;
pub const OOR_ARCH: usize = 72;
pub const CL_PDB_PROPERTIES: usize = 80;
pub const CHIPSET: usize = 88;
/// bGpuBehindBridge..bUpstreamL1PorMobileOnly (6 bytes), upstreamAddressValid at 98.
pub const UPSTREAM_FLAGS: usize = 92;
/// BUSINFO, 10 bytes.
pub const FHB_BUS_INFO: usize = 100;
pub const CHIPSET_ID_INFO: usize = 110;
pub const ACPI_METHOD_DATA: usize = 120;
pub const ACPI_METHOD_DATA_LEN: usize = 484;
pub const HYPERVISOR_TYPE: usize = 604;
pub const IS_PASSTHRU: usize = 608;
pub const SYS_TIMER_OFFSET_NS: usize = 616;
/// GSP_VF_INFO, 40 bytes, to the end.
pub const GSP_VF_INFO: usize = 624;

/// TASK_SIZE on x86-64, what nouveau sends as maxUserVa.
pub const USER_VA_LIMIT: u64 = 0x7FFF_FFFF_F000;
/// The card's mirror of its PCI configuration space behind BAR0.
pub const PCI_MIRROR_BASE: u32 = 0x8_8000;
pub const PCI_MIRROR_SIZE: u32 = 0x1000;

/// PACKED_REGISTRY_ENTRY: nameOffset u32, type u8 + 3 pad, data u32, length u32.
pub const REGISTRY_ENTRY_LEN: usize = 16;
pub const REGISTRY_TYPE_DWORD: u8 = 1;
/// The longest key nouveau accepts, its zero byte included.
pub const REGISTRY_MAX_KEY_LEN: usize = 64;

/// The entries nouveau always sends (`r535_registry_entries`).
pub const DEFAULT_REGISTRY: &[(&str, u32)] =
    &[("RMSecBusResetEnable", 1), ("RMForcePcieConfigSave", 1), ("RMDevidCheckIgnore", 1)];

/// `pci_dev_id`: bus in bits 8..16, device in 3..8, function in 0..3.
pub fn bus_device_func(machine: &Machine) -> u64 {
    (machine.bus as u64) << 8 | ((machine.slot & 0x1F) as u64) << 3 | (machine.function & 7) as u64
}

fn put(b: &mut [u8], at: usize, v: &[u8]) {
    b[at..at + v.len()].copy_from_slice(v);
}

/// `GspSystemInfo` with only the fields nouveau fills: the three BAR addresses (BAR0,
/// BAR1, and BAR3 for instance memory), the bus/device/function, maxUserVa and the PCI
/// config mirror. The ACPI method data stays zero as on a machine without an ACPI handle:
/// bValid 0 and the DOD, JT, MUX and CAPS data with every status and value 0. Everything
/// else (sim buffer, atomics, console, chipset, upstream flags, bus infos, hypervisor,
/// timer offset, VF info) is zero too.
pub fn system_info(machine: &Machine) -> Vec<u8> {
    let mut b = Vec::new();
    b.resize(SYSTEM_INFO_LEN, 0);
    put(&mut b, GPU_PHYS_ADDR, &machine.bar0.to_le_bytes());
    put(&mut b, GPU_PHYS_FB_ADDR, &machine.bar1.to_le_bytes());
    put(&mut b, GPU_PHYS_INST_ADDR, &machine.bar3.to_le_bytes());
    put(&mut b, NV_DOMAIN_BUS_DEVICE_FUNC, &bus_device_func(machine).to_le_bytes());
    put(&mut b, MAX_USER_VA, &USER_VA_LIMIT.to_le_bytes());
    put(&mut b, PCI_CONFIG_MIRROR_BASE, &PCI_MIRROR_BASE.to_le_bytes());
    put(&mut b, PCI_CONFIG_MIRROR_SIZE, &PCI_MIRROR_SIZE.to_le_bytes());
    b
}

/// `PACKED_REGISTRY_TABLE` as `build_registry` packs it: size and count, the 16-byte
/// entries (all DWORD), then each key with its zero byte in order. Keys of 64 bytes or
/// more are skipped, as `add_registry` refuses them.
pub fn registry(entries: &[(&str, u32)]) -> Vec<u8> {
    let kept: Vec<&(&str, u32)> = entries.iter().filter(|(k, _)| k.len() + 1 <= REGISTRY_MAX_KEY_LEN).collect();
    let mut names = 8 + REGISTRY_ENTRY_LEN * kept.len();
    let size = names + kept.iter().map(|(k, _)| k.len() + 1).sum::<usize>();
    let mut b = Vec::new();
    b.resize(size, 0);
    put(&mut b, 0, &(size as u32).to_le_bytes());
    put(&mut b, 4, &(kept.len() as u32).to_le_bytes());
    for (i, (key, value)) in kept.iter().enumerate() {
        let e = 8 + REGISTRY_ENTRY_LEN * i;
        put(&mut b, e, &(names as u32).to_le_bytes());
        b[e + 4] = REGISTRY_TYPE_DWORD;
        put(&mut b, e + 8, &value.to_le_bytes());
        put(&mut b, e + 12, &4u32.to_le_bytes());
        put(&mut b, names, key.as_bytes());
        names += key.len() + 1;
    }
    b
}
