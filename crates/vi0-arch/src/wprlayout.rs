//! Where everything goes at the top of VRAM for the GSP boot, and the numbers of
//! `GspFwWprMeta`, as nouveau's `tu102_gsp_oneinit`, `tu102_gsp_wpr_heap_size` and
//! `tu102_gsp_wpr_meta_init` (`nvkm/subdev/gsp/tu102.c`) compute them for a libos3
//! chip (GA102 and later, so Ada). Sizes from `nvrm/gsp.h`.

use core::fmt;
use crate::gspfw::WprMeta;

/// What the layout could not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `what` needs `needed` bytes below `below`, which is not there.
    TooSmall { what: &'static str, needed: u64, below: u64 },
    /// The VGA workspace given does not lie inside VRAM.
    BadVgaWorkspace { address: u64, size: u64, vram_bytes: u64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooSmall { what, needed, below } => {
                write!(f, "VRAM is too small: {what} needs {needed:#x} bytes below {below:#x}")
            }
            Error::BadVgaWorkspace { address, size, vram_bytes } => write!(
                f,
                "the VGA workspace ({size:#x} bytes at {address:#x}) does not lie inside {vram_bytes:#x} bytes of VRAM"
            ),
        }
    }
}

/// The FRTS region FWSEC writes into WPR2.
pub const FRTS_BYTES: u64 = 0x10_0000;
/// The heap below WPR2 (`gsp->fb.heap`).
pub const NON_WPR_HEAP_BYTES: u64 = 0x10_0000;
/// `GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS3`.
pub const OS_CARVEOUT_BYTES: u64 = 20 << 20;
/// `GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X`.
pub const BASE_RM_BYTES: u64 = 8 << 20;
/// `GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB`.
pub const HEAP_PER_GIB: u64 = 96 << 10;
/// `GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE`.
pub const CLIENT_ALLOC_BYTES: u64 = (48 << 10) * 2048;
/// `GSP_FW_HEAP_SIZE_OVERRIDE_LIBOS3_BAREMETAL_MIN_MB`.
pub const HEAP_MIN_BYTES: u64 = 84 << 20;

/// What the layout is computed from: VRAM, the firmware's sizes and where the host
/// put the firmware in system memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub vram_bytes: u64,
    /// Address and size, when the display is on.
    pub vga_workspace: Option<(u64, u64)>,
    pub bootloader_bytes: u64,
    pub gsp_image_bytes: u64,
    pub signature_bytes: u64,
    pub radix3_address: u64,
    pub bootloader_address: u64,
    pub signature_address: u64,
}

/// Address and size of each region, as offsets into VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub frts: (u64, u64),
    pub boot: (u64, u64),
    pub elf: (u64, u64),
    pub heap: (u64, u64),
    pub wpr: (u64, u64),
    pub non_wpr_heap: (u64, u64),
    pub vga_workspace: (u64, u64),
}

fn down(x: u64, a: u64) -> u64 {
    x & !(a - 1)
}

fn up(x: u64, a: u64) -> u64 {
    x.saturating_add(a - 1) & !(a - 1)
}

fn below(what: &'static str, top: u64, needed: u64) -> Result<u64, Error> {
    top.checked_sub(needed).ok_or(Error::TooSmall { what, needed, below: top })
}

/// The GSP-RM heap inside WPR2 (`tu102_gsp_wpr_heap_size`).
pub fn heap_bytes(vram_bytes: u64) -> u64 {
    let gib = vram_bytes.div_ceil(1 << 30);
    let size = OS_CARVEOUT_BYTES + BASE_RM_BYTES + up(HEAP_PER_GIB.saturating_mul(gib), 1 << 20) + up(CLIENT_ALLOC_BYTES, 1 << 20);
    size.max(HEAP_MIN_BYTES)
}

/// The regions at the top of VRAM, in the order `tu102_gsp_oneinit` places them.
pub fn layout(inputs: &Inputs) -> Result<Layout, Error> {
    let vram = inputs.vram_bytes;
    let vga = match inputs.vga_workspace {
        Some((address, size)) => {
            if address >= vram || address.checked_add(size).map_or(true, |e| e > vram) {
                return Err(Error::BadVgaWorkspace { address, size, vram_bytes: vram });
            }
            (address, size)
        }
        None => (below("the VGA workspace", vram, 0x10_0000)?, 0x10_0000),
    };
    let frts = (below("FRTS", down(vga.0, 0x2_0000), FRTS_BYTES)?, FRTS_BYTES);
    let boot = (down(below("the bootloader", frts.0, inputs.bootloader_bytes)?, 0x1000), inputs.bootloader_bytes);
    let elf = (down(below("the GSP-RM image", boot.0, inputs.gsp_image_bytes)?, 0x1_0000), inputs.gsp_image_bytes);
    let heap_addr = down(below("the GSP-RM heap", elf.0, heap_bytes(vram))?, 0x10_0000);
    let heap = (heap_addr, down(elf.0 - heap_addr, 0x10_0000));
    let wpr_addr = down(below("GspFwWprMeta", heap.0, WprMeta::SIZE as u64)?, 0x10_0000);
    let wpr = (wpr_addr, frts.0 + frts.1 - wpr_addr);
    let non_wpr_heap = (below("the non-WPR heap", wpr.0, NON_WPR_HEAP_BYTES)?, NON_WPR_HEAP_BYTES);
    Ok(Layout { frts, boot, elf, heap, wpr, non_wpr_heap, vga_workspace: vga })
}

/// `GspFwWprMeta` as `tu102_gsp_wpr_meta_init` fills it; the rest stays zero.
pub fn meta(inputs: &Inputs, layout: &Layout) -> WprMeta {
    WprMeta {
        radix3_addr: inputs.radix3_address,
        radix3_elf_size: layout.elf.1,
        bootloader_addr: inputs.bootloader_address,
        bootloader_size: inputs.bootloader_bytes,
        signature_addr: inputs.signature_address,
        signature_size: inputs.signature_bytes,
        rsvd_start: layout.non_wpr_heap.0,
        non_wpr_heap_offset: layout.non_wpr_heap.0,
        non_wpr_heap_size: layout.non_wpr_heap.1,
        wpr_start: layout.wpr.0,
        heap_offset: layout.heap.0,
        heap_size: layout.heap.1,
        fw_offset: layout.elf.0,
        boot_bin_offset: layout.boot.0,
        frts_offset: layout.frts.0,
        frts_size: layout.frts.1,
        wpr_end: down(layout.vga_workspace.0, 0x2_0000),
        fb_size: inputs.vram_bytes,
        vga_workspace_offset: layout.vga_workspace.0,
        vga_workspace_size: layout.vga_workspace.1,
        ..WprMeta::default()
    }
}
