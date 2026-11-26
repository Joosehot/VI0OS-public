//! Running FWSEC on the card's GSP processor (a Falcon): step 2b of docs/GPU.md.
//!
//! FWSEC is the signed program in the card's ROM (`vbios::fwsec`). Run with the
//! FRTS command it builds a protected region (WPR2) at the top of VRAM, which the
//! GSP firmware needs later. This module holds the whole step for the chips from
//! GA102 on (Ada included): where the region goes, the reset of the processor, the
//! transfer of FWSEC into it, the start, and the check of the result.
//!
//! Everything is written against `nvidia::Mmio`, a clock and a DMA buffer, so the
//! kernel supplies the real ones and the tests a fake card. Nothing here has run on
//! a real card.
//!
//! The sequence follows NVIDIA's open-gpu-kernel-modules 535.113.01
//! (`kernel_gsp_ga102.c`, `kernel_gsp_falcon_ga102.c`, `kernel_gsp_frts_tu102.c`,
//! `kernel_gsp_tu102.c`, `kernel_falcon_tu102.c`, `kernel_falcon_ga102.c` and the
//! register headers under `published/ampere/ga102`), checked against Linux nouveau
//! (`nvkm/falcon/ga102.c`, `gm200.c`, `gp102.c`, `base.c`, `nvkm/subdev/gsp/fwsec.c`,
//! `tu102.c`, `ga102.c`). Where the two differ this module does what NVIDIA's does;
//! each such place says so.
//!
//! The steps, as the error messages number them:
//!  1. BOOT_0 names an Ada chip.
//!  2. The card's own start-up firmware has finished.
//!  3. WPR2 is not set yet.
//!  4. The top of VRAM is laid out: where the FRTS region goes.
//!  5. FWSEC is taken from the ROM, with the FRTS command and the signature the
//!     card's fuses select.
//!  6. FWSEC is copied into the DMA memory. Up to here nothing is written to the card.
//!  7. The GSP processor is reset twice and its Falcon core chosen.
//!  8. The DMA set-up.
//!  9. The code and the data are moved, 256 bytes at a time.
//! 10. The boot ROM's parameters, the start address, mailbox 0 = 0, the start.
//! 11. The wait for the halt; the mailboxes are read.
//! 12. The FRTS status is read, and WPR2.
//!
//! What the kernel must give:
//! - `Clock`: microseconds that only go up.
//! - `Dma`: memory the card can read by itself, in one physical piece. Its address
//!   must be a multiple of 256, because the card is told the address without its
//!   low 8 bits: bits 8..40 go to DMATRFBASE and bits 40..49 to DMATRFBASE1. So the
//!   address must be below 2^49; nouveau only ever uses addresses below 2^40. The
//!   card reads it as a bus master with no translation: the PCI bus-master bit must
//!   be set and no IOMMU may stand between.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use core::fmt;
use core::ops::Range;

use crate::nvidia::{self, Mmio};
use crate::vbios::{self, Command, Load};

/// Time for the waits: microseconds since any fixed moment. It must never go back.
pub trait Clock {
    fn micros(&mut self) -> u64;
}

/// Memory the card reads FWSEC from.
pub trait Dma {
    /// The physical address of the first byte, as the card must be told it.
    fn phys(&self) -> u64;
    /// How many bytes there are.
    fn len(&self) -> usize;
    /// Copies `bytes` into the memory, `at` bytes from its start.
    fn write(&mut self, at: usize, bytes: &[u8]);
}

/// Falcon registers, from the processor's base (NVIDIA `dev_falcon_v4.h`).
pub const MAILBOX0: u32 = 0x040;
pub const MAILBOX1: u32 = 0x044;
/// The driver writes BOOT_0 here after a reset (NV_PFALCON_FALCON_RM).
pub const RM: u32 = 0x084;
/// Bit 10: has a RISC-V core. Bit 12: still clearing its memory. Bit 31: ready for a reset.
pub const HWCFG2: u32 = 0x0F4;
pub const HWCFG2_RISCV: u32 = 1 << 10;
pub const HWCFG2_SCRUBBING: u32 = 1 << 12;
pub const HWCFG2_RESET_READY: u32 = 1 << 31;
/// Bit 1 starts the processor, bit 4 reads as halted, bit 6 says the start must go to `CPUCTL_ALIAS`.
pub const CPUCTL: u32 = 0x100;
pub const CPUCTL_START: u32 = 1 << 1;
pub const CPUCTL_HALTED: u32 = 1 << 4;
pub const CPUCTL_ALIAS_EN: u32 = 1 << 6;
/// Where execution starts.
pub const BOOTVEC: u32 = 0x104;
/// Zero lets a transfer run with no context bound.
pub const DMACTL: u32 = 0x10C;
/// The source address without its low 8 bits: bits 8..40 here, bits 40..49 in `DMATRFBASE1`.
pub const DMATRFBASE: u32 = 0x110;
/// Where in the Falcon's memory the block goes (24 bits).
pub const DMATRFMOFFS: u32 = 0x114;
/// The transfer command; bit 1 reads as set when the block has arrived.
pub const DMATRFCMD: u32 = 0x118;
pub const DMATRFCMD_IDLE: u32 = 1 << 1;
pub const DMATRFCMD_SECURE: u32 = 1 << 2;
pub const DMATRFCMD_IMEM: u32 = 1 << 4;
pub const DMATRFCMD_256_BYTES: u32 = 6 << 8;
/// The block's offset from the source address; for code it is also the block's tag.
pub const DMATRFFBOFFS: u32 = 0x11C;
pub const DMATRFBASE1: u32 = 0x128;
pub const CPUCTL_ALIAS: u32 = 0x130;
/// Bit 0 holds the whole processor in reset (NV_PGSP_FALCON_ENGINE).
pub const ENGINE: u32 = 0x3C0;
/// The memory interface (NVIDIA `dev_fbif_v4.h`, at `NV_PGSP_FBIF_BASE`): how
/// transfer context 0 reaches memory. Bits 0..2 = 1: system memory. Bit 2: physical addresses.
pub const FBIF_TRANSCFG0: u32 = 0x600;
/// Bit 7 allows physical addresses with no context.
pub const FBIF_CTL: u32 = 0x624;
pub const FBIF_CTL_ALLOW_PHYS_NO_CTX: u32 = 1 << 7;
/// The second register block, 0x1000 higher (NVIDIA `dev_falcon_second_pri.h`,
/// `dev_riscv_pri.h`). The boot ROM's parameters: the signature algorithm (1 is
/// RSA-3072), the microcode id, the engine mask, where the signature is in the data.
pub const BROM_MOD_SEL: u32 = 0x1180;
pub const BROM_CURR_UCODE_ID: u32 = 0x1198;
pub const BROM_ENGIDMASK: u32 = 0x119C;
pub const BROM_PARAADDR0: u32 = 0x1210;
/// Which core runs. Bit 4 set: the RISC-V core is selected. Bit 0: the choice has taken effect.
pub const BCR_CTRL: u32 = 0x1668;
pub const BCR_CTRL_VALID: u32 = 1 << 0;
pub const BCR_CTRL_RISCV: u32 = 1 << 4;

/// Registers outside the processor that the step reads.
/// Bit 0 clear: the card has a display part (NV_FUSE_STATUS_OPT_DISPLAY, `ga100/dev_fuse.h`).
pub const FUSE_DISPLAY: u32 = 0x82_0C04;
/// Bit 3: the value is valid. Bits 8..32: the address of the VGA workspace in 64 KiB units
/// (NV_PDISP_VGA_WORKSPACE_BASE, `disp/v04_00/dev_disp.h`).
pub const VGA_WORKSPACE: u32 = 0x62_5F04;

/// Bytes moved by one transfer, and the unit Falcon memory is loaded in.
pub const BLOCK: u32 = 256;
/// The FRTS region is one mebibyte (NVIDIA `kgspGetFrtsSize_TU102`; nouveau `tu102_gsp_oneinit`).
pub const FRTS_SIZE: u64 = 0x10_0000;
/// The protected region ends on a 128 KiB step.
pub const WPR_ALIGN: u64 = 0x2_0000;
/// The window at the top of VRAM the VGA workspace must lie in (the size of NV_PRAMIN),
/// and the workspace's own size when it is moved to the end.
pub const VGA_WINDOW: u64 = 0x10_0000;
pub const VGA_MOVED_SIZE: u64 = 0x2_0000;

/// How long each wait may take, in microseconds.
/// The card's own start-up firmware: NVIDIA waits 50 ms + 2 s (`kgspWaitForGfwBootOk_TU102`).
pub const GFW_BOOT_US: u64 = 2_050_000;
/// "Ready for a reset" is waited for 150 us and its absence is not an error (both drivers).
pub const RESET_READY_US: u64 = 150;
/// How long the reset bit is held: nouveau waits 10 us, NVIDIA reads the register 10 times. Both are done.
pub const RESET_PULSE_US: u64 = 10;
pub const RESET_PULSE_READS: u32 = 10;
/// Clearing the memory and switching the core: nouveau gives 20 ms and 10 ms, NVIDIA
/// its general timeout of seconds. One second covers both.
pub const SCRUB_US: u64 = 1_000_000;
pub const CORE_SELECT_US: u64 = 1_000_000;
/// One block of 256 bytes: nouveau gives 2 s.
pub const DMA_BLOCK_US: u64 = 2_000_000;
/// FWSEC running to its halt: nouveau gives 2 s, NVIDIA its general timeout.
pub const HALT_US: u64 = 4_000_000;
/// A wait gives up after this many reads if the clock has not moved at all.
pub const STUCK_READS: u32 = 1_000_000;

/// How long a wait went on before it gave up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Waited {
    pub micros: u64,
    pub reads: u32,
}

impl fmt::Display for Waited {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} us and {} reads", self.micros, self.reads)?;
        if self.micros == 0 && self.reads >= STUCK_READS {
            write!(f, " (the clock does not move)")?;
        }
        Ok(())
    }
}

/// Which of the Falcon's two memories a transfer fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mem {
    /// IMEM, marked secure: the boot ROM checks its signature before running it.
    Code,
    /// DMEM.
    Data,
}

impl Mem {
    /// The transfer command for one block (NVIDIA `kgspExecuteHsFalcon_GA102`;
    /// nouveau `ga102_flcn_dma_init` gives the same bits).
    pub fn command(self) -> u32 {
        match self {
            Mem::Code => DMATRFCMD_256_BYTES | DMATRFCMD_IMEM | DMATRFCMD_SECURE,
            Mem::Data => DMATRFCMD_256_BYTES,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Mem::Code => "code",
            Mem::Data => "data",
        }
    }
}

/// The step that failed, with the register values that show it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// BOOT_0 does not name a chip this sequence is for.
    Chip { boot0: u32 },
    /// The card's own start-up firmware has not finished.
    GfwBoot { mask: u32, progress: u32, waited: Waited },
    /// WPR2 is already there: FWSEC has run since the card was powered on.
    Wpr2AlreadySet { lo: u32, hi: u32 },
    /// The card does not say how much VRAM it has.
    VramSize { register: u32 },
    /// The VGA workspace register points outside VRAM.
    VgaWorkspace { register: u32, vram: u64 },
    /// FWSEC could not be taken from the ROM or prepared.
    Rom(vbios::Error),
    /// FWSEC in the ROM is not for the GSP processor, or names no fuse register.
    NotForGsp { engine_id_mask: u16, ucode_id: u8 },
    /// The DMA memory cannot be used.
    DmaBuffer { why: &'static str, phys: u64, len: usize, needed: usize },
    /// A transfer was asked for that the registers cannot express.
    Transfer { why: &'static str, mem: Mem, base: u64, dest: u32, len: u32 },
    /// After a reset the processor went on clearing its memory.
    Scrubbing { pass: u8, hwcfg2: u32, waited: Waited },
    /// The Falcon core did not take over from the RISC-V core.
    CoreSelect { bcr_ctrl: u32, waited: Waited },
    /// A block did not arrive in the processor's memory.
    DmaBlock { mem: Mem, block: u32, blocks: u32, dest: u32, command: u32, waited: Waited },
    /// FWSEC was started and did not halt.
    Halt { cpuctl: u32, mailbox0: u32, mailbox1: u32, frts_status: u32, waited: Waited },
    /// FWSEC halted and reports an FRTS error.
    Frts { code: u16, frts_status: u32, mailbox0: u32, mailbox1: u32 },
    /// FWSEC halted with no error and WPR2 is not there.
    Wpr2NotSet { lo: u32, hi: u32, mailbox0: u32, mailbox1: u32 },
    /// WPR2 is there and does not start where the FRTS region was asked for.
    Wpr2Elsewhere { lo: u32, hi: u32, expected: u64 },
}

impl From<vbios::Error> for Error {
    fn from(e: vbios::Error) -> Self {
        Error::Rom(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Chip { boot0 } => {
                write!(f, "FWSEC step 1 (which chip): BOOT_0 reads {boot0:#010x}, which is not an Ada chip; nothing was written to the card")
            }
            Error::GfwBoot { mask, progress, waited } => write!(
                f,
                "FWSEC step 2 (the card's own start-up): not finished after {waited}: privilege mask {:#x} = {mask:#010x} (bit 0 must be set), progress {:#x} = {progress:#010x} (low byte must be 0xff); nothing was written to the card",
                nvidia::GFW_BOOT_MASK,
                nvidia::GFW_BOOT
            ),
            Error::Wpr2AlreadySet { lo, hi } => write!(
                f,
                "FWSEC step 3 (is WPR2 free): WPR2 is already set, from {:#x} (registers lo {lo:#010x}, hi {hi:#010x}): FWSEC has already run since power-on and is not run again; nothing was written to the card. A power cycle clears it",
                Wpr2 { lo: *lo, hi: *hi }.start()
            ),
            Error::VramSize { register } => write!(
                f,
                "FWSEC step 4 (top of VRAM): the usable VRAM register {:#x} reads {register:#010x}, which is no size; nothing was written to the card",
                nvidia::USABLE_FB_MB
            ),
            Error::VgaWorkspace { register, vram } => write!(
                f,
                "FWSEC step 4 (top of VRAM): the VGA workspace register {VGA_WORKSPACE:#x} reads {register:#010x}, which points past the {vram:#x} bytes of VRAM; nothing was written to the card"
            ),
            Error::Rom(e) => write!(f, "FWSEC step 5 (FWSEC from the ROM): {e}; nothing was written to the card"),
            Error::NotForGsp { engine_id_mask, ucode_id } => write!(
                f,
                "FWSEC step 5 (FWSEC from the ROM): its engine mask {engine_id_mask:#06x} and microcode id {ucode_id} are not for the GSP processor (mask bit 0x0400, id 1 to 16); nothing was written to the card"
            ),
            Error::DmaBuffer { why, phys, len, needed } => write!(
                f,
                "FWSEC step 6 (DMA memory): {why}: it is at {phys:#x} with {len} bytes, and {needed} bytes are needed; nothing was written to the card"
            ),
            Error::Transfer { why, mem, base, dest, len } => write!(
                f,
                "FWSEC step 9 (transfer of the {}): {why}: source {base:#x}, destination {dest:#x}, {len} bytes",
                mem.name()
            ),
            Error::Scrubbing { pass, hwcfg2, waited } => write!(
                f,
                "FWSEC step 7 (reset of the GSP processor, pass {pass} of 2): it is still clearing its memory after {waited}: HWCFG2 reads {hwcfg2:#010x} (bit 12 must clear)"
            ),
            Error::CoreSelect { bcr_ctrl, waited } => write!(
                f,
                "FWSEC step 7 (reset of the GSP processor, choosing the Falcon core): the switch did not take effect after {waited}: BCR_CTRL reads {bcr_ctrl:#010x} (bit 0 must set)"
            ),
            Error::DmaBlock { mem, block, blocks, dest, command, waited } => write!(
                f,
                "FWSEC step 9 (transfer of the {}): block {block} of {blocks}, for address {dest:#x}, did not arrive after {waited}: DMATRFCMD reads {command:#010x} (bit 1 must set). Is the PCI bus-master bit on?",
                mem.name()
            ),
            Error::Halt { cpuctl, mailbox0, mailbox1, frts_status, waited } => write!(
                f,
                "FWSEC step 11 (running FWSEC): it did not halt after {waited}: CPUCTL reads {cpuctl:#010x} (bit 4 must set), mailboxes {mailbox0:#010x} {mailbox1:#010x}, FRTS status {frts_status:#010x}"
            ),
            Error::Frts { code, frts_status, mailbox0, mailbox1 } => write!(
                f,
                "FWSEC step 12 (the FRTS result): FWSEC halted with FRTS error {code:#06x} (status register {:#x} = {frts_status:#010x}), mailboxes {mailbox0:#010x} {mailbox1:#010x}",
                vbios::FRTS_ERROR_REG
            ),
            Error::Wpr2NotSet { lo, hi, mailbox0, mailbox1 } => write!(
                f,
                "FWSEC step 12 (the FRTS result): FWSEC halted with no FRTS error, and WPR2 is not set (registers lo {lo:#010x}, hi {hi:#010x}), mailboxes {mailbox0:#010x} {mailbox1:#010x}"
            ),
            Error::Wpr2Elsewhere { lo, hi, expected } => write!(
                f,
                "FWSEC step 12 (the FRTS result): WPR2 starts at {:#x} and the FRTS region was asked for at {expected:#x} (registers lo {lo:#010x}, hi {hi:#010x})",
                Wpr2 { lo: *lo, hi: *hi }.start()
            ),
        }
    }
}

/// Reads until `read` says done (its first value), then gives its second value.
/// The time is taken before each read, so a value read in time always counts.
fn poll<T>(clock: &mut impl Clock, limit: u64, mut read: impl FnMut() -> (bool, T)) -> Result<T, (T, Waited)> {
    let start = clock.micros();
    let mut reads = 0u32;
    loop {
        let micros = clock.micros().saturating_sub(start);
        let (done, value) = read();
        reads = reads.saturating_add(1);
        if done {
            return Ok(value);
        }
        if micros >= limit || (micros == 0 && reads >= STUCK_READS) {
            return Err((value, Waited { micros, reads }));
        }
    }
}

/// The bounds of the protected region as the card states them: the raw values of
/// NV_PFB_PRI_MMU_WPR2_ADDR_LO and _HI. Bits 4..32 of each are an address in 4 KiB pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wpr2 {
    pub lo: u32,
    pub hi: u32,
}

impl Wpr2 {
    pub fn read(io: &mut impl Mmio) -> Wpr2 {
        Wpr2 { lo: io.read32(vbios::WPR2_LO_REG as u32), hi: io.read32(vbios::WPR2_HI_REG as u32) }
    }

    /// The region exists when the upper bound is not zero (NVIDIA `kgspIsWpr2Up_TU102`).
    /// A register that is not there (all ones) is not a region.
    pub fn is_set(&self) -> bool {
        self.hi >> 4 != 0 && self.hi != 0xFFFF_FFFF
    }

    /// Where the region starts, in bytes of VRAM.
    pub fn start(&self) -> u64 {
        ((self.lo >> 4) as u64) << 12
    }

    /// The upper bound in bytes of VRAM, as the register gives it. The sources only
    /// test it against zero: whether it is the last page or the one after is not said.
    pub fn upper(&self) -> u64 {
        ((self.hi >> 4) as u64) << 12
    }
}

/// The top of VRAM, as far as FWSEC-FRTS needs it. The later GSP boot adds, below
/// `frts` and downwards: the bootloader (4 KiB steps), the GSP image (64 KiB steps),
/// the firmware's heap and the WPR metadata (1 MiB steps), and under those the
/// non-WPR heap (NVIDIA `kgspCalculateFbLayout_TU102`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FbLayout {
    /// Usable VRAM in bytes.
    pub vram: u64,
    /// The VGA workspace: from its start to the end of VRAM.
    pub vga_workspace: Range<u64>,
    /// Where the protected region ends: the workspace's start, down to a 128 KiB step.
    pub wpr_end: u64,
    /// The FRTS region: the mebibyte below `wpr_end`.
    pub frts: Range<u64>,
}

/// The layout from the raw values of three registers: `nvidia::USABLE_FB_MB`,
/// `FUSE_DISPLAY` and `VGA_WORKSPACE`.
///
/// The rule is NVIDIA's `kgspCalculateFbLayout_TU102` (with `kmemsysReadUsableFbSize_GA102`
/// and `kdispGetVgaWorkspaceBase_v04_00`), and nouveau's `tu102_gsp_oneinit`
/// (with `ga102_fb_vidmem_size` and `tu102_gsp_vga_workspace_addr`) computes the same:
/// the workspace is where the display register says if that is within the last
/// mebibyte; if the register points lower it is the last 128 KiB; with no display or
/// no valid value it is the last mebibyte.
pub fn fb_layout(usable_fb_mb: u32, fuse_display: u32, vga_workspace: u32) -> Result<FbLayout, Error> {
    // Less than four mebibytes cannot hold the layout; all ones is a register that is not there.
    if usable_fb_mb < 4 || usable_fb_mb == 0xFFFF_FFFF {
        return Err(Error::VramSize { register: usable_fb_mb });
    }
    let vram = (usable_fb_mb as u64) << 20;
    let has_display = fuse_display & 1 == 0;
    let start = if has_display && vga_workspace & 0x8 != 0 && vga_workspace != 0xFFFF_FFFF {
        let said = ((vga_workspace >> 8) as u64) << 16;
        if said >= vram {
            return Err(Error::VgaWorkspace { register: vga_workspace, vram });
        }
        if said < vram - VGA_WINDOW { vram - VGA_MOVED_SIZE } else { said }
    } else {
        vram - VGA_WINDOW
    };
    let wpr_end = start & !(WPR_ALIGN - 1);
    Ok(FbLayout { vram, vga_workspace: start..vram, wpr_end, frts: wpr_end - FRTS_SIZE..wpr_end })
}

/// Reads the three registers and lays out the top of VRAM. Writes nothing.
pub fn read_fb_layout(io: &mut impl Mmio) -> Result<FbLayout, Error> {
    let usable = io.read32(nvidia::USABLE_FB_MB);
    let fuse = io.read32(FUSE_DISPLAY);
    let vga = io.read32(VGA_WORKSPACE);
    fb_layout(usable, fuse, vga)
}

/// Waits until the card's own start-up firmware is done: the privilege mask lets the
/// host read the progress, and the progress is 0xFF (NVIDIA `kgspWaitForGfwBootOk_TU102`).
/// Only then are the VRAM size and the fuses to be trusted. Writes nothing.
pub fn wait_gfw_boot(io: &mut impl Mmio, clock: &mut impl Clock) -> Result<(), Error> {
    poll(clock, GFW_BOOT_US, || {
        let mask = io.read32(nvidia::GFW_BOOT_MASK);
        let progress = io.read32(nvidia::GFW_BOOT);
        (mask & 1 != 0 && mask != 0xFFFF_FFFF && nvidia::gfw_boot_done(progress), (mask, progress))
    })
    .map(|_| ())
    .map_err(|((mask, progress), waited)| Error::GfwBoot { mask, progress, waited })
}

/// True for the chips this sequence is written for: Ada (AD102 to AD107).
pub fn chip_is_known(boot0: u32) -> bool {
    nvidia::chip(boot0).is_some_and(|c| c.needs_firmware())
}

/// FWSEC from the ROM, ready to load: the FRTS command for `layout` and the
/// signature the card's fuses select are patched in. Reads the fuse register;
/// writes nothing.
pub fn prepare(io: &mut impl Mmio, rom: &[u8], layout: &FbLayout) -> Result<(Load, Prepared), Error> {
    let fwsec = vbios::fwsec(rom)?;
    let (engine_id_mask, ucode_id) = match fwsec.desc {
        vbios::Descriptor::V3(d) => (d.engine_id_mask, d.ucode_id),
        vbios::Descriptor::V2(_) => (0, 0),
    };
    if fwsec.desc.version() != 3 {
        // `load` says why a version 2 descriptor cannot be run here.
        fwsec.load(rom, Command::Sb, 0)?;
    }
    let fuse_at = match fwsec.fuse_register() {
        Some(at) if engine_id_mask & 0x0400 != 0 => at as u32,
        _ => return Err(Error::NotForGsp { engine_id_mask, ucode_id }),
    };
    let fuse = io.read32(fuse_at);
    let signature = if fwsec.desc.signature_count() == 0 { None } else { Some(fwsec.signature_index(fuse)?) };
    let load = fwsec.load(rom, Command::Frts { addr: layout.frts.start, size: layout.frts.end - layout.frts.start }, fuse)?;
    Ok((load, Prepared { fuse_register: fuse_at, fuse, fuse_version: vbios::fuse_version(fuse), signature }))
}

/// What `prepare` read and chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prepared {
    /// The fuse register for this microcode, and its raw value.
    pub fuse_register: u32,
    pub fuse: u32,
    /// The version the fuses ask for, and which of the ROM's signatures has it.
    pub fuse_version: u32,
    pub signature: Option<usize>,
}

fn blocks(len: u32) -> u32 {
    len.div_ceil(BLOCK)
}

/// The bytes of the DMA memory that the transfers of `load` read.
pub fn dma_bytes(load: &Load) -> usize {
    let code = load.imem_src as usize + (blocks(load.imem_len) * BLOCK) as usize;
    let data = load.dmem_src as usize + (blocks(load.dmem_len) * BLOCK) as usize;
    code.max(data).max(load.bytes.len())
}

/// Checks the DMA memory against what the card's registers can express and copies
/// FWSEC into it, padded with zeroes to whole blocks. Touches no register.
pub fn place(dma: &mut impl Dma, load: &Load) -> Result<(), Error> {
    let (phys, len, needed) = (dma.phys(), dma.len(), dma_bytes(load));
    let fail = |why| Err(Error::DmaBuffer { why, phys, len, needed });
    if phys % BLOCK as u64 != 0 {
        return fail("its address is not a multiple of 256");
    }
    if phys.checked_add(needed as u64).is_none_or(|end| end > 1 << 49) {
        return fail("its address does not fit the card's 49 bits");
    }
    if len < needed {
        return fail("it is too small");
    }
    if load.imem_src % BLOCK != 0 || load.dmem_src % BLOCK != 0 || load.imem_virt % BLOCK != 0 {
        return fail("FWSEC's code and data do not start on multiples of 256");
    }
    if phys + (load.imem_src as u64) < load.imem_virt as u64 {
        return fail("its address is lower than the address FWSEC's code is linked at");
    }
    dma.write(0, &load.bytes);
    if needed > load.bytes.len() {
        dma.write(load.bytes.len(), &vec![0u8; needed - load.bytes.len()]);
    }
    Ok(())
}

/// A Falcon processor, by where its registers start behind BAR0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Falcon(pub u32);

impl Falcon {
    pub const GSP: Falcon = Falcon(nvidia::GSP);

    fn rd(&self, io: &mut impl Mmio, reg: u32) -> u32 {
        io.read32(self.0 + reg)
    }

    fn wr(&self, io: &mut impl Mmio, reg: u32, value: u32) {
        io.write32(self.0 + reg, value)
    }

    /// One pulse of the reset bit, then the wait for the memory to be cleared.
    /// NVIDIA `kflcnSecureReset_TU102` with `kflcnPreResetWait_GA10X`, `kgspResetHw_TU102`
    /// and `kflcnWaitForResetToFinish_GA102`; nouveau `gp102_flcn_reset_eng`.
    pub fn reset_engine(&self, io: &mut impl Mmio, clock: &mut impl Clock, pass: u8) -> Result<(), Error> {
        // The processor may never say it is ready: both drivers go on after 150 us.
        let _ = poll(clock, RESET_READY_US, || (self.rd(io, HWCFG2) & HWCFG2_RESET_READY != 0, ()));
        for held in [true, false] {
            let engine = self.rd(io, ENGINE);
            self.wr(io, ENGINE, if held { engine | 1 } else { engine & !1 });
            for _ in 0..RESET_PULSE_READS {
                self.rd(io, ENGINE);
            }
            if held {
                let _ = poll(clock, RESET_PULSE_US, || (false, ()));
            }
        }
        self.wait_scrubbed(io, clock, pass)
    }

    /// Waits until the processor has cleared its memory after a reset (HWCFG2 bit 12).
    pub fn wait_scrubbed(&self, io: &mut impl Mmio, clock: &mut impl Clock, pass: u8) -> Result<(), Error> {
        poll(clock, SCRUB_US, || {
            let v = self.rd(io, HWCFG2);
            (v & HWCFG2_SCRUBBING == 0 && v != 0xFFFF_FFFF, v)
        })
        .map(|_| ())
        .map_err(|(hwcfg2, waited)| Error::Scrubbing { pass, hwcfg2, waited })
    }

    /// Makes the Falcon core the one that runs, where the processor also has a RISC-V
    /// core and that one is selected. Must not be called while the reset bit is held.
    /// NVIDIA `kflcnSwitchToFalcon_GA10X`; nouveau `ga102_flcn_select`.
    pub fn select_falcon_core(&self, io: &mut impl Mmio, clock: &mut impl Clock) -> Result<(), Error> {
        if self.rd(io, HWCFG2) & HWCFG2_RISCV == 0 || self.rd(io, BCR_CTRL) & BCR_CTRL_RISCV == 0 {
            return Ok(());
        }
        self.wr(io, BCR_CTRL, 0);
        poll(clock, CORE_SELECT_US, || {
            let v = self.rd(io, BCR_CTRL);
            (v & BCR_CTRL_VALID != 0 && v != 0xFFFF_FFFF, v)
        })
        .map(|_| ())
        .map_err(|(bcr_ctrl, waited)| Error::CoreSelect { bcr_ctrl, waited })
    }

    /// The whole reset as NVIDIA's `kflcnReset_TU102` does it for a processor that is
    /// not in the master enable register: two passes of reset and core choice, then
    /// the core choice and the scrub wait once more, and BOOT_0 into `RM`.
    pub fn reset(&self, io: &mut impl Mmio, clock: &mut impl Clock, boot0: u32) -> Result<(), Error> {
        for pass in 1..=2 {
            self.reset_engine(io, clock, pass)?;
            self.select_falcon_core(io, clock)?;
        }
        self.select_falcon_core(io, clock)?;
        self.wait_scrubbed(io, clock, 2)?;
        self.wr(io, RM, boot0);
        Ok(())
    }

    /// Lets the processor fetch from system memory by physical address with no context
    /// bound. NVIDIA `kflcnDisableCtxReq_TU102` and the TRANSCFG lines of
    /// `kgspExecuteHsFalcon_GA102`; nouveau `ga102_flcn_fw_load`.
    pub fn dma_setup(&self, io: &mut impl Mmio) {
        let ctl = self.rd(io, FBIF_CTL);
        self.wr(io, FBIF_CTL, ctl | FBIF_CTL_ALLOW_PHYS_NO_CTX);
        self.wr(io, DMACTL, 0);
        let cfg = self.rd(io, FBIF_TRANSCFG0);
        self.wr(io, FBIF_TRANSCFG0, (cfg & !0x7) | 0x5);
    }

    /// Moves `len` bytes (rounded up to whole blocks) into the processor's memory.
    /// `base` is the physical address the block offsets count from, `dest` the
    /// address in the Falcon's memory, `offset` the first block's offset from `base`.
    /// NVIDIA `s_dmaTransfer_GA102`; nouveau `nvkm_falcon_dma_wr` with `ga102_flcn_dma`.
    pub fn transfer(&self, io: &mut impl Mmio, clock: &mut impl Clock, mem: Mem, base: u64, dest: u32, offset: u32, len: u32) -> Result<u32, Error> {
        let fail = |why| Err(Error::Transfer { why, mem, base, dest, len });
        let count = blocks(len);
        if base % BLOCK as u64 != 0 || base >> 49 != 0 {
            return fail("the source address is not a multiple of 256 below 2^49");
        }
        if dest % BLOCK != 0 || offset % BLOCK != 0 {
            return fail("the destination or the offset is not a multiple of 256");
        }
        let span = count as u64 * BLOCK as u64;
        if dest as u64 + span > 1 << 24 || offset as u64 + span > 1 << 32 {
            return fail("the blocks do not fit the registers");
        }
        self.wr(io, DMATRFBASE, (base >> 8) as u32);
        self.wr(io, DMATRFBASE1, ((base >> 40) & 0x1FF) as u32);
        for block in 0..count {
            let at = block * BLOCK;
            self.wr(io, DMATRFMOFFS, dest + at);
            self.wr(io, DMATRFFBOFFS, offset + at);
            self.wr(io, DMATRFCMD, mem.command());
            poll(clock, DMA_BLOCK_US, || {
                let v = self.rd(io, DMATRFCMD);
                (v & DMATRFCMD_IDLE != 0 && v != 0xFFFF_FFFF, v)
            })
            .map_err(|(command, waited)| Error::DmaBlock { mem, block: block + 1, blocks: count, dest: dest + at, command, waited })?;
        }
        Ok(count)
    }

    /// What the boot ROM needs to check the signature: where it is in the data, for
    /// which engine and microcode, and the algorithm.
    /// NVIDIA `kgspExecuteHsFalcon_GA102`; nouveau `ga102_flcn_fw_boot` writes the same.
    pub fn boot_rom_parameters(&self, io: &mut impl Mmio, load: &Load) {
        self.wr(io, BROM_PARAADDR0, load.pkc_data_offset);
        self.wr(io, BROM_ENGIDMASK, load.engine_id_mask as u32);
        self.wr(io, BROM_CURR_UCODE_ID, load.ucode_id as u32);
        self.wr(io, BROM_MOD_SEL, 1);
    }

    /// Everything between the reset and the start: the DMA set-up, the code (as
    /// secure) and the data from the memory at `phys`, the boot ROM's parameters and
    /// the start address. Gives the number of code and data blocks moved.
    ///
    /// The code blocks are tagged from the address the code is linked at, and
    /// execution starts there, as NVIDIA's driver does (nouveau tags from zero and
    /// starts at zero: the same wherever FWSEC is linked at zero).
    pub fn load(&self, io: &mut impl Mmio, clock: &mut impl Clock, phys: u64, load: &Load) -> Result<(u32, u32), Error> {
        let code_base = (phys + load.imem_src as u64).checked_sub(load.imem_virt as u64).ok_or(Error::Transfer {
            why: "the memory lies lower than the address the code is linked at",
            mem: Mem::Code,
            base: phys,
            dest: load.imem_dst,
            len: load.imem_len,
        })?;
        self.dma_setup(io);
        let code = self.transfer(io, clock, Mem::Code, code_base, load.imem_dst, load.imem_virt, load.imem_len)?;
        let data = self.transfer(io, clock, Mem::Data, phys + load.dmem_src as u64, load.dmem_dst, 0, load.dmem_len)?;
        self.boot_rom_parameters(io, load);
        self.wr(io, BOOTVEC, load.imem_virt);
        Ok((code, data))
    }

    /// Starts the processor, through the alias register when CPUCTL says so
    /// (NVIDIA `kflcnStartCpu_TU102`).
    pub fn start(&self, io: &mut impl Mmio) {
        if self.rd(io, CPUCTL) & CPUCTL_ALIAS_EN != 0 {
            self.wr(io, CPUCTL_ALIAS, CPUCTL_START);
        } else {
            self.wr(io, CPUCTL, CPUCTL_START);
        }
    }

    /// Waits for the program to halt. On a timeout gives CPUCTL as last read.
    pub fn wait_halt(&self, io: &mut impl Mmio, clock: &mut impl Clock) -> Result<(), (u32, Waited)> {
        poll(clock, HALT_US, || {
            let v = self.rd(io, CPUCTL);
            (v & CPUCTL_HALTED != 0 && v != 0xFFFF_FFFF, v)
        })
        .map(|_| ())
    }

    pub fn mailboxes(&self, io: &mut impl Mmio) -> (u32, u32) {
        (self.rd(io, MAILBOX0), self.rd(io, MAILBOX1))
    }
}

/// What a successful run did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frts {
    pub layout: FbLayout,
    pub prepared: Prepared,
    /// Blocks of 256 bytes moved into the code and the data memory.
    pub code_blocks: u32,
    pub data_blocks: u32,
    /// The protected region as the card states it afterwards.
    pub wpr2: Wpr2,
    /// The mailboxes after the halt. Mailbox 0 was zero at the start; nouveau takes
    /// anything else as a failure, NVIDIA's driver does not look.
    pub mailbox0: u32,
    pub mailbox1: u32,
    /// The raw FRTS status register (its upper half is the error, zero here).
    pub frts_status: u32,
}

/// Checks what FWSEC left: no FRTS error, WPR2 set, and WPR2 starting where the
/// region was asked for (NVIDIA `s_executeFwsec_TU102`). Reads only.
pub fn check_frts(io: &mut impl Mmio, layout: &FbLayout, mailbox0: u32, mailbox1: u32) -> Result<(Wpr2, u32), Error> {
    let frts_status = io.read32(vbios::FRTS_ERROR_REG as u32);
    let code = (frts_status >> 16) as u16;
    if code != 0 {
        return Err(Error::Frts { code, frts_status, mailbox0, mailbox1 });
    }
    let wpr2 = Wpr2::read(io);
    if !wpr2.is_set() {
        return Err(Error::Wpr2NotSet { lo: wpr2.lo, hi: wpr2.hi, mailbox0, mailbox1 });
    }
    if wpr2.start() != layout.frts.start {
        return Err(Error::Wpr2Elsewhere { lo: wpr2.lo, hi: wpr2.hi, expected: layout.frts.start });
    }
    Ok((wpr2, frts_status))
}

/// Runs FWSEC-FRTS on the GSP processor, start to finish.
///
/// Nothing is written to the card before the chip is known, its own start-up is
/// done, WPR2 is seen to be free, the layout is computed, FWSEC is found and
/// signed for this card's fuses, and the DMA memory is accepted. If WPR2 is already
/// set the run stops there (`Error::Wpr2AlreadySet`), as NVIDIA's driver does.
pub fn run_fwsec_frts(io: &mut impl Mmio, clock: &mut impl Clock, dma: &mut impl Dma, rom: &[u8]) -> Result<Frts, Error> {
    let boot0 = io.read32(nvidia::BOOT_0 as u32);
    if !chip_is_known(boot0) {
        return Err(Error::Chip { boot0 });
    }
    wait_gfw_boot(io, clock)?;
    let before = Wpr2::read(io);
    if before.is_set() {
        return Err(Error::Wpr2AlreadySet { lo: before.lo, hi: before.hi });
    }
    let layout = read_fb_layout(io)?;
    let (load, prepared) = prepare(io, rom, &layout)?;
    place(dma, &load)?;

    let falcon = Falcon::GSP;
    falcon.reset(io, clock, boot0)?;
    let (code_blocks, data_blocks) = falcon.load(io, clock, dma.phys(), &load)?;
    io.write32(falcon.0 + MAILBOX0, 0);
    falcon.start(io);
    let halted = falcon.wait_halt(io, clock);
    let (mailbox0, mailbox1) = falcon.mailboxes(io);
    if let Err((cpuctl, waited)) = halted {
        let frts_status = io.read32(vbios::FRTS_ERROR_REG as u32);
        return Err(Error::Halt { cpuctl, mailbox0, mailbox1, frts_status, waited });
    }
    let (wpr2, frts_status) = check_frts(io, &layout, mailbox0, mailbox1)?;
    Ok(Frts { layout, prepared, code_blocks, data_blocks, wpr2, mailbox0, mailbox1, frts_status })
}

/// What `run_fwsec_frts` would do, in plain lines, from the ROM and registers that
/// are only read. `dma` is the DMA memory's address and length if it is known yet.
/// The last line says whether a run would go ahead.
pub fn plan(io: &mut impl Mmio, rom: &[u8], dma: Option<(u64, usize)>) -> Vec<String> {
    let mut out = Vec::new();
    // The first thing that would stop a run.
    let mut stop: Option<String> = None;
    fn note(stop: &mut Option<String>, e: Error) {
        if stop.is_none() {
            *stop = Some(e.to_string());
        }
    }

    let boot0 = io.read32(nvidia::BOOT_0 as u32);
    match nvidia::chip(boot0) {
        Some(c) => out.push(format!("chip: BOOT_0 {boot0:#010x}, {} ({})", c.name().unwrap_or("unnamed"), c.family())),
        None => out.push(format!("chip: BOOT_0 {boot0:#010x}, no chip answers")),
    }
    if !chip_is_known(boot0) {
        note(&mut stop, Error::Chip { boot0 });
    }

    let (mask, progress) = (io.read32(nvidia::GFW_BOOT_MASK), io.read32(nvidia::GFW_BOOT));
    let gfw_done = mask & 1 != 0 && mask != 0xFFFF_FFFF && nvidia::gfw_boot_done(progress);
    out.push(format!(
        "the card's own start-up: {} (mask {mask:#010x}, progress {progress:#010x}); a run waits up to {} ms for it",
        if gfw_done { "finished" } else { "NOT finished" },
        GFW_BOOT_US / 1000
    ));
    if !gfw_done {
        note(&mut stop, Error::GfwBoot { mask, progress, waited: Waited { micros: 0, reads: 1 } });
    }

    let wpr2 = Wpr2::read(io);
    if wpr2.is_set() {
        out.push(format!("WPR2: ALREADY SET, from {:#x} (lo {:#010x}, hi {:#010x})", wpr2.start(), wpr2.lo, wpr2.hi));
        note(&mut stop, Error::Wpr2AlreadySet { lo: wpr2.lo, hi: wpr2.hi });
    } else {
        out.push(format!("WPR2: not set (lo {:#010x}, hi {:#010x}), so FWSEC has not run since power-on", wpr2.lo, wpr2.hi));
    }

    let (usable, fuse_display, vga) = (io.read32(nvidia::USABLE_FB_MB), io.read32(FUSE_DISPLAY), io.read32(VGA_WORKSPACE));
    out.push(format!(
        "top of VRAM from: usable VRAM register {usable:#x} ({usable} MiB), display fuse {fuse_display:#010x} ({}), VGA workspace register {vga:#010x} ({})",
        if fuse_display & 1 == 0 { "has a display part" } else { "no display part" },
        if vga & 0x8 != 0 && vga != 0xFFFF_FFFF { "valid" } else { "not valid" }
    ));
    let layout = match fb_layout(usable, fuse_display, vga) {
        Ok(l) => {
            out.push(format!("VGA workspace: {:#x} to {:#x}", l.vga_workspace.start, l.vga_workspace.end));
            out.push(format!(
                "FRTS region: {:#x} to {:#x} ({} KiB), sent to FWSEC as page {:#x}, {:#x} pages",
                l.frts.start,
                l.frts.end,
                (l.frts.end - l.frts.start) >> 10,
                l.frts.start >> 12,
                (l.frts.end - l.frts.start) >> 12
            ));
            Some(l)
        }
        Err(e) => {
            out.push("FRTS region: cannot be placed".to_string());
            note(&mut stop, e);
            None
        }
    };

    // Without a layout the rest is still shown, for a region at the lowest place one can be.
    let shown = layout.clone().unwrap_or(FbLayout { vram: 4 << 20, vga_workspace: 3 << 20..4 << 20, wpr_end: 3 << 20, frts: 2 << 20..3 << 20 });
    match prepare(io, rom, &shown) {
        Ok((load, p)) => {
            out.push(format!(
                "signature: fuse register {:#x} reads {:#x}, so version {}; the ROM's signature number {} is used",
                p.fuse_register,
                p.fuse,
                p.fuse_version,
                p.signature.map_or("none".to_string(), |i| (i + 1).to_string())
            ));
            out.push(format!(
                "code: {} bytes in {} blocks of 256, to IMEM {:#x} as secure, tagged from {:#x}",
                load.imem_len,
                blocks(load.imem_len),
                load.imem_dst,
                load.imem_virt
            ));
            out.push(format!("data: {} bytes in {} blocks of 256, to DMEM {:#x}", load.dmem_len, blocks(load.dmem_len), load.dmem_dst));
            out.push(format!(
                "boot ROM: signature at data offset {:#x}, engine mask {:#06x}, microcode id {}, RSA-3072; start address {:#x}",
                load.pkc_data_offset, load.engine_id_mask, load.ucode_id, load.imem_virt
            ));
            if load.imem_virt != load.boot_addr {
                out.push(format!("note: nouveau would start at {:#x}; NVIDIA's driver starts at {:#x}, and so does VO", load.boot_addr, load.imem_virt));
            }
            let needed = dma_bytes(&load);
            match dma {
                Some((phys, len)) => {
                    out.push(format!("DMA memory: {needed} bytes needed; {len} bytes at {phys:#x}"));
                    struct Probe(u64, usize);
                    impl Dma for Probe {
                        fn phys(&self) -> u64 {
                            self.0
                        }
                        fn len(&self) -> usize {
                            self.1
                        }
                        fn write(&mut self, _: usize, _: &[u8]) {}
                    }
                    if let Err(e) = place(&mut Probe(phys, len), &load) {
                        note(&mut stop, e);
                    }
                }
                None => out.push(format!("DMA memory: {needed} bytes needed, at an address that is a multiple of 256 below 2^49; none given yet")),
            }
        }
        Err(e) => {
            out.push("FWSEC: cannot be prepared from this ROM".to_string());
            note(&mut stop, e);
        }
    }

    let gsp = Falcon::GSP;
    let (hwcfg2, bcr, cpuctl) = (gsp.rd(io, HWCFG2), gsp.rd(io, BCR_CTRL), gsp.rd(io, CPUCTL));
    out.push(format!(
        "GSP processor now: HWCFG2 {hwcfg2:#010x} ({}), BCR_CTRL {bcr:#010x} ({} core selected), CPUCTL {cpuctl:#010x} ({}; start through {})",
        if hwcfg2 & HWCFG2_SCRUBBING != 0 { "clearing its memory" } else { "memory cleared" },
        if hwcfg2 & HWCFG2_RISCV != 0 && bcr & BCR_CTRL_RISCV != 0 { "RISC-V" } else { "Falcon" },
        if cpuctl & CPUCTL_HALTED != 0 { "halted" } else { "not halted" },
        if cpuctl & CPUCTL_ALIAS_EN != 0 { "CPUCTL_ALIAS" } else { "CPUCTL" }
    ));
    out.push("a run would then: reset the GSP processor twice, choose its Falcon core, move the code and the data, set the boot ROM's parameters, start it, wait for the halt, and check the FRTS status and WPR2".to_string());
    out.push(match stop {
        None => "verdict: a run would go ahead".to_string(),
        Some(why) => format!("verdict: a run would stop: {why}"),
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::println;
    use std::rc::Rc;

    const G: u32 = nvidia::GSP;
    const BOOT0: u32 = 0x194 << 20 | 0xA1;
    const DMA_PHYS: u64 = 0x1_2345_6700;

    /// A clock that moves `step` microseconds each time it is asked.
    struct Ticks {
        now: u64,
        step: u64,
    }

    impl Clock for Ticks {
        fn micros(&mut self) -> u64 {
            self.now += self.step;
            self.now
        }
    }

    fn ticks() -> Ticks {
        Ticks { now: 1000, step: 50 }
    }

    /// Host memory the fake card reads by itself, as the real one does by DMA.
    type Host = Rc<RefCell<Vec<u8>>>;

    struct HostDma {
        phys: u64,
        memory: Host,
    }

    impl Dma for HostDma {
        fn phys(&self) -> u64 {
            self.phys
        }
        fn len(&self) -> usize {
            self.memory.borrow().len()
        }
        fn write(&mut self, at: usize, bytes: &[u8]) {
            self.memory.borrow_mut()[at..at + bytes.len()].copy_from_slice(bytes);
        }
    }

    /// One block the fake card fetched.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Block {
        mem: Mem,
        dest: u32,
        tag: u32,
        /// Where in the host memory the bytes came from.
        from: usize,
    }

    /// A card whose GSP processor is modelled as far as the sequence goes. A write to
    /// a register the sequence has no business with panics; a write at the wrong
    /// moment is noted in `wrong`.
    struct Card {
        host: Host,
        host_phys: u64,
        // Registers outside the processor.
        boot0: u32,
        gfw_mask: u32,
        gfw_boot: u32,
        usable_mb: u32,
        fuse_display: u32,
        vga: u32,
        fuse: u32,
        wpr2_lo: u32,
        wpr2_hi: u32,
        frts_status: u32,
        // How this card behaves.
        riscv_after_reset: bool,
        alias_en: bool,
        reset_ready: bool,
        scrub_reads: u32,
        scrub_forever: bool,
        select_never: bool,
        dma_stuck_at: Option<usize>,
        never_halts: bool,
        frts_error: u16,
        wpr2_moved: bool,
        no_region: bool,
        /// Where FWSEC's command buffer is in its data (the fake reads the region from it).
        cmd_in: usize,
        // The processor's state.
        engine: u32,
        resets: u32,
        scrub_left: u32,
        bcr: u32,
        select_left: u32,
        rm: u32,
        fbif_ctl: u32,
        dmactl: u32,
        transcfg: u32,
        base: u32,
        base1: u32,
        moffs: u32,
        fboffs: u32,
        cmd: u32,
        cmd_left: u32,
        brom: BTreeMap<u32, u32>,
        bootvec: Option<u32>,
        mailbox0: u32,
        mailbox1: u32,
        started: bool,
        halt_left: u32,
        imem: BTreeMap<u32, (Vec<u8>, bool)>,
        dmem: BTreeMap<u32, Vec<u8>>,
        blocks: Vec<Block>,
        writes: Vec<(u32, u32)>,
        wrong: Vec<String>,
    }

    fn card(host: &Host, cmd_in: usize) -> Card {
        Card {
            host: host.clone(),
            host_phys: DMA_PHYS,
            boot0: BOOT0,
            gfw_mask: 1,
            gfw_boot: 0xFF,
            usable_mb: 0x2FF0,
            fuse_display: 0,
            vga: 0x02FE_F008,
            fuse: 0,
            wpr2_lo: 0,
            wpr2_hi: 0,
            frts_status: 0xDEAD_0000,
            riscv_after_reset: true,
            alias_en: false,
            reset_ready: true,
            scrub_reads: 3,
            scrub_forever: false,
            select_never: false,
            dma_stuck_at: None,
            never_halts: false,
            frts_error: 0,
            wpr2_moved: false,
            no_region: false,
            cmd_in,
            engine: 0,
            resets: 0,
            scrub_left: 0,
            bcr: BCR_CTRL_RISCV | BCR_CTRL_VALID,
            select_left: 0,
            rm: 0,
            fbif_ctl: 0x10,
            dmactl: 1,
            transcfg: 0x100,
            base: 0,
            base1: 0,
            moffs: 0,
            fboffs: 0,
            cmd: DMATRFCMD_IDLE,
            cmd_left: 0,
            brom: BTreeMap::new(),
            bootvec: None,
            mailbox0: 0x1234,
            mailbox1: 0x5678,
            started: false,
            halt_left: 0,
            imem: BTreeMap::new(),
            dmem: BTreeMap::new(),
            blocks: Vec::new(),
            writes: Vec::new(),
            wrong: Vec::new(),
        }
    }

    impl Card {
        fn in_reset(&self) -> bool {
            self.engine & 1 != 0
        }

        fn scrubbing(&self) -> bool {
            self.scrub_forever && self.resets > 0 || self.scrub_left > 0
        }

        /// The reset bit was released: the processor forgets everything.
        fn come_out_of_reset(&mut self) {
            self.resets += 1;
            self.scrub_left = self.scrub_reads;
            self.bcr = if self.riscv_after_reset { BCR_CTRL_RISCV | BCR_CTRL_VALID } else { BCR_CTRL_VALID };
            (self.fbif_ctl, self.dmactl, self.transcfg) = (0x10, 1, 0x100);
            (self.base, self.base1, self.moffs, self.fboffs, self.cmd) = (0, 0, 0, 0, DMATRFCMD_IDLE);
            self.brom.clear();
            self.bootvec = None;
            self.started = false;
            self.imem.clear();
            self.dmem.clear();
            self.blocks.clear();
        }

        /// The card fetches one block from host memory.
        fn fetch(&mut self, cmd: u32) {
            if self.fbif_ctl & FBIF_CTL_ALLOW_PHYS_NO_CTX == 0 || self.dmactl != 0 || self.transcfg & 0x7 != 0x5 {
                self.wrong.push(format!("a transfer before the DMA set-up (FBIF_CTL {:#x}, DMACTL {:#x}, TRANSCFG {:#x})", self.fbif_ctl, self.dmactl, self.transcfg));
                return;
            }
            if cmd & !(DMATRFCMD_IMEM | DMATRFCMD_SECURE) != DMATRFCMD_256_BYTES {
                self.wrong.push(format!("transfer command {cmd:#x}"));
                return;
            }
            let source = ((self.base as u64 | (self.base1 as u64) << 32) << 8) + self.fboffs as u64;
            let host = self.host.borrow();
            let from = source.wrapping_sub(self.host_phys) as usize;
            let Some(bytes) = (source >= self.host_phys).then(|| host.get(from..from + 256)).flatten() else {
                self.wrong.push(format!("a transfer from {source:#x}, outside the DMA memory"));
                return;
            };
            let mem = if cmd & DMATRFCMD_IMEM != 0 { Mem::Code } else { Mem::Data };
            match mem {
                Mem::Code => self.imem.insert(self.moffs, (bytes.to_vec(), cmd & DMATRFCMD_SECURE != 0)).is_some(),
                Mem::Data => self.dmem.insert(self.moffs, bytes.to_vec()).is_some(),
            };
            if self.dma_stuck_at == Some(self.blocks.len()) {
                self.cmd_left = u32::MAX;
            } else {
                self.cmd_left = 2;
            }
            self.blocks.push(Block { mem, dest: self.moffs, tag: self.fboffs, from });
        }

        fn dmem_bytes(&self) -> Vec<u8> {
            self.dmem.values().flatten().copied().collect()
        }

        /// The start bit was written: FWSEC "runs".
        fn start(&mut self) {
            let has = |r| self.brom.contains_key(&r);
            if self.imem.is_empty() || self.dmem.is_empty() || !(has(BROM_PARAADDR0) && has(BROM_ENGIDMASK) && has(BROM_CURR_UCODE_ID)) || self.brom.get(&BROM_MOD_SEL) != Some(&1) || self.bootvec.is_none() {
                self.wrong.push("started before the code, the data, the boot ROM's parameters and the start address were there".to_string());
                return;
            }
            if self.imem.values().any(|(_, secure)| !secure) {
                self.wrong.push("code that is not marked secure".to_string());
            }
            if self.rm != self.boot0 {
                self.wrong.push(format!("RM holds {:#x}, not BOOT_0", self.rm));
            }
            self.started = true;
            self.halt_left = 5;
            if self.never_halts {
                return;
            }
            self.mailbox0 = 0;
            self.frts_status = (self.frts_error as u32) << 16 | 0x0001;
            if self.frts_error != 0 || self.no_region {
                return;
            }
            // The region is where the command in the data says.
            let d = self.dmem_bytes();
            let word = |n: usize| u32::from_le_bytes(d[self.cmd_in + 4 * n..self.cmd_in + 4 * n + 4].try_into().unwrap());
            let (page, pages) = (word(8), word(9));
            let page = if self.wpr2_moved { page - 0x20 } else { page };
            self.wpr2_lo = page << 4;
            // The fake's own choice for the upper bound: the last 128 KiB step.
            self.wpr2_hi = (page + pages - 0x20) << 4;
        }
    }

    impl Mmio for Card {
        fn read32(&mut self, offset: u32) -> u32 {
            match offset {
                0 => self.boot0,
                nvidia::GFW_BOOT_MASK => self.gfw_mask,
                nvidia::GFW_BOOT => self.gfw_boot,
                nvidia::USABLE_FB_MB => self.usable_mb,
                FUSE_DISPLAY => self.fuse_display,
                VGA_WORKSPACE => self.vga,
                0x82_41C0..=0x82_41FC => self.fuse,
                0x1F_A824 => self.wpr2_lo,
                0x1F_A828 => self.wpr2_hi,
                0x1438 => self.frts_status,
                _ if offset < G || offset >= G + 0x2000 => panic!("read of register {offset:#x}, which the sequence has no business with"),
                _ => match offset - G {
                    MAILBOX0 => self.mailbox0,
                    MAILBOX1 => self.mailbox1,
                    HWCFG2 => {
                        let busy = self.scrubbing();
                        self.scrub_left = self.scrub_left.saturating_sub(1);
                        HWCFG2_RISCV | if busy { HWCFG2_SCRUBBING } else { 0 } | if self.reset_ready { HWCFG2_RESET_READY } else { 0 }
                    }
                    CPUCTL => {
                        let alias = if self.alias_en { CPUCTL_ALIAS_EN } else { 0 };
                        if !self.started {
                            return CPUCTL_HALTED | alias;
                        }
                        self.halt_left = self.halt_left.saturating_sub(1);
                        alias | if self.halt_left == 0 && !self.never_halts { CPUCTL_HALTED } else { 0 }
                    }
                    DMATRFCMD => {
                        if self.cmd_left > 0 && self.cmd_left != u32::MAX {
                            self.cmd_left -= 1;
                        }
                        self.cmd | if self.cmd_left == 0 { DMATRFCMD_IDLE } else { 0 }
                    }
                    ENGINE => self.engine,
                    FBIF_CTL => self.fbif_ctl,
                    FBIF_TRANSCFG0 => self.transcfg,
                    BCR_CTRL => {
                        if self.select_left > 0 && !self.select_never {
                            self.select_left -= 1;
                            if self.select_left == 0 {
                                self.bcr |= BCR_CTRL_VALID;
                            }
                        }
                        self.bcr
                    }
                    other => panic!("read of GSP register {other:#x}, which the sequence has no business with"),
                },
            }
        }

        fn write32(&mut self, offset: u32, value: u32) {
            assert!((G..G + 0x2000).contains(&offset), "write of {value:#x} to register {offset:#x}, which the sequence must not touch");
            self.writes.push((offset - G, value));
            let reg = offset - G;
            if reg == ENGINE {
                let was = self.in_reset();
                self.engine = value;
                if was && !self.in_reset() {
                    self.come_out_of_reset();
                }
                return;
            }
            if self.in_reset() {
                self.wrong.push(format!("register {reg:#x} written while the reset bit is held"));
                return;
            }
            if self.scrubbing() {
                self.wrong.push(format!("register {reg:#x} written while the memory is being cleared"));
                return;
            }
            if self.started {
                self.wrong.push(format!("register {reg:#x} written after the start"));
                return;
            }
            if self.resets == 0 {
                self.wrong.push(format!("register {reg:#x} written before any reset"));
                return;
            }
            if reg != BCR_CTRL && self.bcr & BCR_CTRL_RISCV != 0 {
                self.wrong.push(format!("register {reg:#x} written while the RISC-V core is selected"));
                return;
            }
            match reg {
                BCR_CTRL => {
                    assert_eq!(value, 0, "BCR_CTRL");
                    self.bcr = 0;
                    self.select_left = 3;
                }
                RM => self.rm = value,
                FBIF_CTL => self.fbif_ctl = value,
                DMACTL => self.dmactl = value,
                FBIF_TRANSCFG0 => self.transcfg = value,
                DMATRFBASE => self.base = value,
                DMATRFBASE1 => self.base1 = value,
                DMATRFMOFFS => self.moffs = value,
                DMATRFFBOFFS => self.fboffs = value,
                DMATRFCMD => {
                    self.cmd = value;
                    self.fetch(value);
                }
                BROM_PARAADDR0 | BROM_ENGIDMASK | BROM_CURR_UCODE_ID | BROM_MOD_SEL => {
                    if self.imem.is_empty() || self.dmem.is_empty() {
                        self.wrong.push(format!("boot ROM parameter {reg:#x} written before the code and the data"));
                    }
                    self.brom.insert(reg, value);
                }
                BOOTVEC => self.bootvec = Some(value),
                MAILBOX0 => self.mailbox0 = value,
                MAILBOX1 => self.mailbox1 = value,
                CPUCTL | CPUCTL_ALIAS => {
                    assert_eq!(value, CPUCTL_START);
                    if (reg == CPUCTL_ALIAS) != self.alias_en {
                        self.wrong.push(format!("started through register {reg:#x}"));
                    }
                    self.start();
                }
                other => panic!("write of {value:#x} to GSP register {other:#x}, which the sequence must not touch"),
            }
        }
    }

    /// The hand-built ROM of the vbios tests, a card for it, and DMA memory.
    fn bench() -> (Vec<u8>, Card, HostDma) {
        let rom = vbios::tests::rom(3);
        let cmd_in = vbios::fwsec(&rom).unwrap().interface.cmd_in as usize;
        let host: Host = Rc::new(RefCell::new(vec![0xEE; 0x1000]));
        (rom, card(&host, cmd_in), HostDma { phys: DMA_PHYS, memory: host })
    }

    /// The layout of the fake card: 0x2FF0 MiB, the workspace the last mebibyte of it.
    const VRAM: u64 = 0x2FF0 << 20;
    const FRTS_AT: u64 = 0x2_FEE0_0000;

    #[test]
    fn lays_out_the_top_of_vram() {
        // The display register points into the last mebibyte: that is the workspace.
        let l = fb_layout(0x2FF0, 0, 0x02FE_F308).unwrap();
        assert_eq!((l.vram, l.vga_workspace.clone(), l.wpr_end, l.frts.clone()), (VRAM, 0x2_FEF3_0000..VRAM, 0x2_FEF2_0000, 0x2_FEE2_0000..0x2_FEF2_0000));
        // Exactly the last mebibyte.
        assert_eq!(fb_layout(0x2FF0, 0, 0x02FE_F008).unwrap().frts, 0x2_FEE0_0000..0x2_FEF0_0000);
        // It points lower: the workspace is taken to be the last 128 KiB.
        let l = fb_layout(0x2FF0, 0, 0x0100_0008).unwrap();
        assert_eq!((l.vga_workspace, l.frts), (VRAM - 0x2_0000..VRAM, VRAM - 0x12_0000..VRAM - 0x2_0000));
        // Not valid, or no display part: the last mebibyte.
        for (fuse, vga) in [(0, 0x02FE_F300), (1, 0x02FE_F308), (0, 0xFFFF_FFFF)] {
            let l = fb_layout(0x2FF0, fuse, vga).unwrap();
            assert_eq!((l.vga_workspace, l.frts), (VRAM - 0x10_0000..VRAM, VRAM - 0x20_0000..VRAM - 0x10_0000));
        }
        assert_eq!(fb_layout(0, 0, 0), Err(Error::VramSize { register: 0 }));
        assert_eq!(fb_layout(0xFFFF_FFFF, 0, 0), Err(Error::VramSize { register: 0xFFFF_FFFF }));
        assert_eq!(fb_layout(0x2FF0, 0, 0x02FF_0008), Err(Error::VgaWorkspace { register: 0x02FF_0008, vram: VRAM }));
        // The fake card's own values.
        assert_eq!(fb_layout(0x2FF0, 0, 0x02FE_F008).unwrap().frts, FRTS_AT..FRTS_AT + FRTS_SIZE);
    }

    #[test]
    fn the_register_fields() {
        assert_eq!((Mem::Code.command(), Mem::Data.command()), (0x614, 0x600));
        let w = Wpr2 { lo: 0x02FE_E000, hi: 0x02FE_EE00 };
        assert_eq!((w.is_set(), w.start(), w.upper()), (true, FRTS_AT, 0x2_FEEE_0000));
        assert!(!Wpr2 { lo: 0, hi: 0 }.is_set() && !Wpr2 { lo: 0, hi: 0xF }.is_set() && !Wpr2 { lo: !0, hi: !0 }.is_set());
        assert!(chip_is_known(BOOT0) && !chip_is_known(0x172 << 20) && !chip_is_known(0) && !chip_is_known(!0));
    }

    #[test]
    fn runs_fwsec_frts() {
        let (rom, mut card, mut dma) = bench();
        card.fuse = 0b10;
        let done = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &rom).unwrap();
        assert_eq!(card.wrong, Vec::<String>::new());

        let fwsec = vbios::fwsec(&rom).unwrap();
        let load = fwsec.load(&rom, Command::Frts { addr: FRTS_AT, size: FRTS_SIZE }, 0b10).unwrap();
        assert_eq!(done.layout.frts, FRTS_AT..FRTS_AT + FRTS_SIZE);
        assert_eq!(done.prepared, Prepared { fuse_register: 0x82_41C4, fuse: 0b10, fuse_version: 2, signature: Some(1) });
        assert_eq!((done.code_blocks, done.data_blocks), (1, 3));
        assert_eq!((done.wpr2.start(), done.wpr2.is_set()), (FRTS_AT, true));
        assert_eq!((done.mailbox0, done.mailbox1, done.frts_status), (0, 0x5678, 1));

        // The host memory holds FWSEC as prepared, and the card fetched all of it:
        // the code first, each block once, in order, to the right addresses.
        assert_eq!(&dma.memory.borrow()[..load.bytes.len()], &load.bytes[..]);
        let code: Vec<u8> = card.imem.values().flat_map(|(b, _)| b.clone()).collect();
        assert_eq!(code, &load.bytes[..0x100]);
        assert_eq!(card.dmem_bytes(), &load.bytes[0x100..]);
        assert!(card.imem.values().all(|(_, secure)| *secure));
        assert_eq!(card.imem.keys().copied().collect::<Vec<_>>(), [0x1000]);
        assert_eq!(card.dmem.keys().copied().collect::<Vec<_>>(), [0x3000, 0x3100, 0x3200]);
        // The code is linked at 0x2000: its block is tagged so, and it starts there.
        assert_eq!(
            card.blocks,
            [
                Block { mem: Mem::Code, dest: 0x1000, tag: 0x2000, from: 0 },
                Block { mem: Mem::Data, dest: 0x3000, tag: 0, from: 0x100 },
                Block { mem: Mem::Data, dest: 0x3100, tag: 0x100, from: 0x200 },
                Block { mem: Mem::Data, dest: 0x3200, tag: 0x200, from: 0x300 },
            ]
        );
        assert_eq!(card.bootvec, Some(0x2000));
        assert_eq!(card.brom, BTreeMap::from([(BROM_PARAADDR0, 0x40), (BROM_ENGIDMASK, 0x400), (BROM_CURR_UCODE_ID, 2), (BROM_MOD_SEL, 1)]));
        assert_eq!((card.resets, card.rm, card.transcfg, card.fbif_ctl, card.dmactl), (2, BOOT0, 0x105, 0x90, 0));

        // Every write, in order.
        let base = DMA_PHYS - 0x2000;
        let mut expected = vec![(ENGINE, 1), (ENGINE, 0), (BCR_CTRL, 0), (ENGINE, 1), (ENGINE, 0), (BCR_CTRL, 0), (RM, BOOT0)];
        expected.extend([(FBIF_CTL, 0x90), (DMACTL, 0), (FBIF_TRANSCFG0, 0x105)]);
        expected.extend([(DMATRFBASE, (base >> 8) as u32), (DMATRFBASE1, (base >> 40) as u32), (DMATRFMOFFS, 0x1000), (DMATRFFBOFFS, 0x2000), (DMATRFCMD, 0x614)]);
        let base = DMA_PHYS + 0x100;
        expected.extend([(DMATRFBASE, (base >> 8) as u32), (DMATRFBASE1, (base >> 40) as u32)]);
        for n in 0..3 {
            expected.extend([(DMATRFMOFFS, 0x3000 + 0x100 * n), (DMATRFFBOFFS, 0x100 * n), (DMATRFCMD, 0x600)]);
        }
        expected.extend([(BROM_PARAADDR0, 0x40), (BROM_ENGIDMASK, 0x400), (BROM_CURR_UCODE_ID, 2), (BROM_MOD_SEL, 1), (BOOTVEC, 0x2000), (MAILBOX0, 0), (CPUCTL, 2)]);
        assert_eq!(card.writes, expected);
    }

    #[test]
    fn other_cards_that_work() {
        // The Falcon core is already selected, the start goes through the alias
        // register, and the processor never says it is ready for a reset.
        let (rom, mut card, mut dma) = bench();
        (card.riscv_after_reset, card.alias_en, card.reset_ready) = (false, true, false);
        let done = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &rom).unwrap();
        assert_eq!(card.wrong, Vec::<String>::new());
        assert_eq!(done.prepared.signature, Some(0));
        assert!(!card.writes.iter().any(|w| w.0 == BCR_CTRL || w.0 == CPUCTL));
        assert_eq!(card.writes.last(), Some(&(CPUCTL_ALIAS, 2)));
    }

    /// Runs on a card changed by `change` and gives the error and the card.
    fn fails(change: impl FnOnce(&mut Card)) -> (Error, Card) {
        let (rom, mut card, mut dma) = bench();
        change(&mut card);
        let e = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &rom).unwrap_err();
        (e, card)
    }

    #[test]
    fn stops_before_writing_anything() {
        let (e, card) = fails(|c| c.boot0 = 0x172 << 20);
        assert_eq!(e, Error::Chip { boot0: 0x172 << 20 });
        assert!(card.writes.is_empty());

        let (e, card) = fails(|c| c.gfw_boot = 0x12);
        let Error::GfwBoot { mask: 1, progress: 0x12, waited } = e else { panic!("{e:?}") };
        assert!(waited.micros >= GFW_BOOT_US && card.writes.is_empty());
        assert!(e.to_string().contains("step 2") && e.to_string().contains("0x00000012"), "{e}");
        let (e, _) = fails(|c| c.gfw_mask = 0);
        assert!(matches!(e, Error::GfwBoot { mask: 0, progress: 0xFF, .. }));

        let (e, card) = fails(|c| (c.wpr2_lo, c.wpr2_hi) = (0x02FE_E000, 0x02FE_EE00));
        assert_eq!(e, Error::Wpr2AlreadySet { lo: 0x02FE_E000, hi: 0x02FE_EE00 });
        assert!(card.writes.is_empty());
        assert!(e.to_string().contains("already set, from 0x2fee00000"), "{e}");

        let (e, card) = fails(|c| c.usable_mb = 0);
        assert_eq!(e, Error::VramSize { register: 0 });
        assert!(card.writes.is_empty());

        // The fuses ask for a version the ROM has no signature for.
        let (e, card) = fails(|c| c.fuse = 1);
        assert_eq!(e, Error::Rom(vbios::Error::NoSignature { fuse_version: 1, versions: 0b101 }));
        assert!(card.writes.is_empty());

        // A ROM with no FWSEC in it, and one whose FWSEC needs a loader.
        let (_, mut card, mut dma) = bench();
        let e = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &[0u8; 64]).unwrap_err();
        assert!(matches!(e, Error::Rom(_)) && card.writes.is_empty());
        let e = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &vbios::tests::rom(2)).unwrap_err();
        assert!(matches!(e, Error::Rom(vbios::Error::Version { version: 2, .. })) && card.writes.is_empty(), "{e:?}");
    }

    #[test]
    fn refuses_dma_memory_the_card_cannot_use() {
        let (rom, mut card, _) = bench();
        let memory = |phys: u64, len: usize| HostDma { phys, memory: Rc::new(RefCell::new(vec![0; len])) };
        for (mut dma, why) in [
            (memory(DMA_PHYS + 4, 0x1000), "its address is not a multiple of 256"),
            (memory(1 << 49, 0x1000), "its address does not fit the card's 49 bits"),
            (memory(DMA_PHYS, 0x3FF), "it is too small"),
            (memory(0x1000, 0x1000), "its address is lower than the address FWSEC's code is linked at"),
        ] {
            let e = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &rom).unwrap_err();
            let Error::DmaBuffer { why: said, needed: 0x400, .. } = e else { panic!("{e:?}") };
            assert_eq!(said, why);
            assert!(card.writes.is_empty() && dma.memory.borrow().iter().all(|b| *b == 0));
        }
        // An address above 4 GiB and above 2^40 goes into both base registers.
        let (rom, mut card, mut dma) = bench();
        (card.host_phys, dma.phys) = (0x1AB_0000_4200, 0x1AB_0000_4200);
        run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &rom).unwrap();
        assert_eq!(card.wrong, Vec::<String>::new());
        assert!(card.writes.contains(&(DMATRFBASE1, 0x1)) && card.writes.contains(&(DMATRFBASE, 0xAB00_0043)));
    }

    #[test]
    fn the_waits_end() {
        let (e, card) = fails(|c| c.scrub_forever = true);
        let Error::Scrubbing { pass: 1, hwcfg2, waited } = e else { panic!("{e:?}") };
        assert!(hwcfg2 & HWCFG2_SCRUBBING != 0 && waited.micros >= SCRUB_US);
        assert_eq!(card.writes, [(ENGINE, 1), (ENGINE, 0)]);
        assert!(e.to_string().contains("pass 1 of 2") && e.to_string().contains("HWCFG2 reads 0x80001400"), "{e}");

        let (e, card) = fails(|c| c.select_never = true);
        let Error::CoreSelect { bcr_ctrl: 0, waited } = e else { panic!("{e:?}") };
        assert!(waited.micros >= CORE_SELECT_US);
        assert_eq!(card.writes, [(ENGINE, 1), (ENGINE, 0), (BCR_CTRL, 0)]);

        // The second data block never arrives.
        let (e, card) = fails(|c| c.dma_stuck_at = Some(2));
        let Error::DmaBlock { mem: Mem::Data, block: 2, blocks: 3, dest: 0x3100, command: 0x600, waited } = e else { panic!("{e:?}") };
        assert!(waited.micros >= DMA_BLOCK_US && card.wrong.is_empty() && !card.started);
        assert!(e.to_string().contains("block 2 of 3") && e.to_string().contains("bus-master"), "{e}");

        let (e, card) = fails(|c| c.never_halts = true);
        let Error::Halt { cpuctl: 0, mailbox0: 0, mailbox1: 0x5678, frts_status: 0xDEAD_0000, waited } = e else { panic!("{e:?}") };
        assert!(waited.micros >= HALT_US && card.wrong.is_empty() && card.started);
        assert!(e.to_string().contains("did not halt") && e.to_string().contains("0xdead0000"), "{e}");
    }

    #[test]
    fn a_clock_that_does_not_move_ends_the_waits_too() {
        let (rom, mut card, mut dma) = bench();
        card.scrub_forever = true;
        let e = run_fwsec_frts(&mut card, &mut Ticks { now: 5, step: 0 }, &mut dma, &rom).unwrap_err();
        let Error::Scrubbing { waited, .. } = e else { panic!("{e:?}") };
        assert_eq!(waited, Waited { micros: 0, reads: STUCK_READS });
        assert!(e.to_string().contains("the clock does not move"), "{e}");
    }

    #[test]
    fn reads_what_fwsec_left() {
        let (e, card) = fails(|c| c.frts_error = 0x00A5);
        assert_eq!(e, Error::Frts { code: 0x00A5, frts_status: 0x00A5_0001, mailbox0: 0, mailbox1: 0x5678 });
        assert!(card.wrong.is_empty() && e.to_string().contains("FRTS error 0x00a5"), "{e}");

        let (e, _) = fails(|c| c.no_region = true);
        assert_eq!(e, Error::Wpr2NotSet { lo: 0, hi: 0, mailbox0: 0, mailbox1: 0x5678 });

        let (e, _) = fails(|c| c.wpr2_moved = true);
        assert_eq!(e, Error::Wpr2Elsewhere { lo: 0x02FE_DE00, hi: 0x02FE_EC00, expected: FRTS_AT });
        assert!(e.to_string().contains("starts at 0x2fede0000"), "{e}");

        // check_frts alone, on registers set by hand.
        let layout = fb_layout(0x2FF0, 0, 0x02FE_F008).unwrap();
        let (_, mut card, _) = bench();
        card.frts_status = 0;
        assert_eq!(check_frts(&mut card, &layout, 7, 8), Err(Error::Wpr2NotSet { lo: 0, hi: 0, mailbox0: 7, mailbox1: 8 }));
        (card.wpr2_lo, card.wpr2_hi) = (0x02FE_E000, 0x02FE_EE00);
        assert_eq!(check_frts(&mut card, &layout, 7, 8), Ok((Wpr2 { lo: 0x02FE_E000, hi: 0x02FE_EE00 }, 0)));
    }

    #[test]
    fn the_fake_card_notices_steps_out_of_order() {
        let (rom, mut card, mut dma) = bench();
        let layout = read_fb_layout(&mut card).unwrap();
        let (load, _) = prepare(&mut card, &rom, &layout).unwrap();
        place(&mut dma, &load).unwrap();
        let gsp = Falcon::GSP;

        // Loading with no reset before it.
        gsp.dma_setup(&mut card);
        assert!(card.wrong[0].contains("before any reset"), "{:?}", card.wrong);

        // The start with nothing loaded.
        card.wrong.clear();
        gsp.reset(&mut card, &mut ticks(), BOOT0).unwrap();
        gsp.start(&mut card);
        assert!(card.wrong[0].contains("started before"), "{:?}", card.wrong);

        // A transfer before the DMA set-up.
        card.wrong.clear();
        gsp.transfer(&mut card, &mut ticks(), Mem::Data, DMA_PHYS, 0, 0, 256).unwrap();
        assert!(card.wrong[0].contains("before the DMA set-up"), "{:?}", card.wrong);

        // The boot ROM's parameters before the code.
        card.wrong.clear();
        gsp.boot_rom_parameters(&mut card, &load);
        assert!(card.wrong[0].contains("before the code and the data"), "{:?}", card.wrong);

        // A write while the reset bit is held, and one after the start.
        card.wrong.clear();
        card.write32(G + ENGINE, 1);
        card.write32(G + BOOTVEC, 0);
        assert!(card.wrong[0].contains("while the reset bit is held"), "{:?}", card.wrong);
        card.wrong.clear();
        gsp.reset(&mut card, &mut ticks(), BOOT0).unwrap();
        gsp.load(&mut card, &mut ticks(), DMA_PHYS, &load).unwrap();
        gsp.start(&mut card);
        assert_eq!(card.wrong, Vec::<String>::new());
        gsp.boot_rom_parameters(&mut card, &load);
        assert!(card.wrong[0].contains("after the start"), "{:?}", card.wrong);

        // A transfer from outside the DMA memory.
        gsp.reset(&mut card, &mut ticks(), BOOT0).unwrap();
        card.wrong.clear();
        gsp.dma_setup(&mut card);
        gsp.transfer(&mut card, &mut ticks(), Mem::Data, DMA_PHYS + 0x1000, 0, 0, 256).unwrap();
        assert!(card.wrong[0].contains("outside the DMA memory"), "{:?}", card.wrong);
    }

    #[test]
    #[should_panic(expected = "must not touch")]
    fn the_fake_card_rejects_a_register_the_sequence_must_not_touch() {
        let (_, mut card, _) = bench();
        Falcon::GSP.reset(&mut card, &mut ticks(), BOOT0).unwrap();
        card.write32(G + 0x048, 0);
    }

    #[test]
    fn refuses_transfers_the_registers_cannot_express() {
        let (_, mut card, _) = bench();
        let gsp = Falcon::GSP;
        for (base, dest, offset, len) in [(DMA_PHYS + 1, 0, 0, 256), (1 << 49, 0, 0, 256), (DMA_PHYS, 0x80, 0, 256), (DMA_PHYS, 0, 0x10, 256), (DMA_PHYS, 0xFF_FF00, 0, 257)] {
            let e = gsp.transfer(&mut card, &mut ticks(), Mem::Code, base, dest, offset, len).unwrap_err();
            assert!(matches!(e, Error::Transfer { .. }) && e.to_string().contains("step 9"), "{e}");
        }
        assert!(card.writes.is_empty());
    }

    #[test]
    fn the_plan_writes_nothing_and_says_what_a_run_would_do() {
        let (rom, mut card, _) = bench();
        card.fuse = 0b10;
        let lines = plan(&mut card, &rom, Some((DMA_PHYS, 0x1000)));
        assert!(card.writes.is_empty());
        let text = lines.join("\n");
        for part in [
            "chip: BOOT_0 0x194000a1, AD104 (Ada Lovelace)",
            "the card's own start-up: finished",
            "WPR2: not set",
            "usable VRAM register 0x2ff0 (12272 MiB)",
            "VGA workspace: 0x2fef00000 to 0x2ff000000",
            "FRTS region: 0x2fee00000 to 0x2fef00000 (1024 KiB), sent to FWSEC as page 0x2fee00, 0x100 pages",
            "signature: fuse register 0x8241c4 reads 0x2, so version 2; the ROM's signature number 2 is used",
            "code: 256 bytes in 1 blocks of 256, to IMEM 0x1000 as secure, tagged from 0x2000",
            "data: 768 bytes in 3 blocks of 256, to DMEM 0x3000",
            "boot ROM: signature at data offset 0x40, engine mask 0x0400, microcode id 2, RSA-3072; start address 0x2000",
            "note: nouveau would start at 0x0",
            "DMA memory: 1024 bytes needed; 4096 bytes at 0x123456700",
            "RISC-V core selected",
            "verdict: a run would go ahead",
        ] {
            assert!(text.contains(part), "{part}\n{text}");
        }

        // The plan agrees with the run about what stops it.
        (card.wpr2_lo, card.wpr2_hi) = (0x02FE_E000, 0x02FE_EE00);
        let lines = plan(&mut card, &rom, None);
        assert!(lines.last().unwrap().starts_with("verdict: a run would stop: FWSEC step 3"), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("none given yet")));
        let (_, mut card, _) = bench();
        let lines = plan(&mut card, &rom, Some((DMA_PHYS + 1, 0x1000)));
        assert!(lines.last().unwrap().contains("step 6") && card.writes.is_empty(), "{lines:?}");
        card.gfw_boot = 0;
        card.usable_mb = 0;
        let lines = plan(&mut card, &[0u8; 16], None);
        assert!(lines.last().unwrap().contains("step 2") && lines.iter().any(|l| l.contains("cannot be prepared")), "{lines:?}");
    }

    #[test]
    fn every_error_names_its_step() {
        let w = Waited { micros: 7, reads: 3 };
        let all = [
            Error::Chip { boot0: 1 },
            Error::GfwBoot { mask: 1, progress: 2, waited: w },
            Error::Wpr2AlreadySet { lo: 1, hi: 2 },
            Error::VramSize { register: 1 },
            Error::VgaWorkspace { register: 1, vram: 2 },
            Error::Rom(vbios::Error::Missing { what: "x", offset: 0 }),
            Error::NotForGsp { engine_id_mask: 1, ucode_id: 2 },
            Error::DmaBuffer { why: "x", phys: 1, len: 2, needed: 3 },
            Error::Scrubbing { pass: 1, hwcfg2: 2, waited: w },
            Error::CoreSelect { bcr_ctrl: 1, waited: w },
            Error::Transfer { why: "x", mem: Mem::Code, base: 1, dest: 2, len: 3 },
            Error::DmaBlock { mem: Mem::Data, block: 1, blocks: 2, dest: 3, command: 4, waited: w },
            Error::Halt { cpuctl: 1, mailbox0: 2, mailbox1: 3, frts_status: 4, waited: w },
            Error::Frts { code: 1, frts_status: 2, mailbox0: 3, mailbox1: 4 },
            Error::Wpr2NotSet { lo: 1, hi: 2, mailbox0: 3, mailbox1: 4 },
            Error::Wpr2Elsewhere { lo: 1, hi: 2, expected: 3 },
        ];
        let steps: Vec<u32> = all
            .iter()
            .map(|e| {
                let text = e.to_string();
                let rest = text.strip_prefix("FWSEC step ").unwrap_or_else(|| panic!("{text}"));
                rest[..rest.find(' ').unwrap()].parse().unwrap()
            })
            .collect();
        assert_eq!(steps, [1, 2, 3, 4, 4, 5, 5, 6, 7, 7, 9, 9, 11, 12, 12, 12]);
    }

    /// With `VI0_VBIOS` naming a ROM saved from a real card: the whole run against
    /// the fake card with the real FWSEC, and the plan printed.
    #[test]
    fn the_real_rom_if_there_is_one() {
        let Ok(path) = std::env::var("VI0_VBIOS") else { return };
        let rom = std::fs::read(&path).unwrap();
        let fwsec = vbios::fwsec(&rom).unwrap();
        let host: Host = Rc::new(RefCell::new(vec![0xEE; 0x2_0000]));
        let mut card = card(&host, fwsec.interface.cmd_in as usize);
        let mut dma = HostDma { phys: DMA_PHYS, memory: host };

        println!("plan for {path} on the fake card (its register values are made up):");
        for line in plan(&mut card, &rom, Some((dma.phys, dma.len()))) {
            println!("  {line}");
        }
        assert!(card.writes.is_empty());

        let done = run_fwsec_frts(&mut card, &mut ticks(), &mut dma, &rom).unwrap();
        assert_eq!(card.wrong, Vec::<String>::new());
        let load = fwsec.load(&rom, Command::Frts { addr: FRTS_AT, size: FRTS_SIZE }, card.fuse).unwrap();
        let code: Vec<u8> = card.imem.values().flat_map(|(b, _)| b.clone()).collect();
        let mut moved = code.clone();
        moved.extend(card.dmem_bytes());
        assert!(moved == load.bytes, "the bytes the card fetched are not Load::bytes");
        assert_eq!(code.len() as u32, load.imem_len.div_ceil(256) * 256);
        assert!(card.imem.values().all(|(_, secure)| *secure));
        assert_eq!(card.imem.keys().next(), Some(&load.imem_dst));
        assert_eq!(card.dmem.keys().next(), Some(&load.dmem_dst));
        assert_eq!((done.code_blocks, done.data_blocks), (load.imem_len.div_ceil(256), load.dmem_len / 256));
        assert_eq!(card.blocks.len() as u32, done.code_blocks + done.data_blocks);
        assert_eq!(card.brom, BTreeMap::from([(BROM_PARAADDR0, load.pkc_data_offset), (BROM_ENGIDMASK, load.engine_id_mask as u32), (BROM_CURR_UCODE_ID, load.ucode_id as u32), (BROM_MOD_SEL, 1)]));
        assert_eq!((done.wpr2.start(), card.bootvec), (FRTS_AT, Some(load.imem_virt)));
        println!("run on the fake card: {} code and {} data blocks, signature number {:?}, WPR2 from {:#x}, mailboxes {:#x} {:#x}", done.code_blocks, done.data_blocks, done.prepared.signature.map(|i| i + 1), done.wpr2.start(), done.mailbox0, done.mailbox1);
    }
}
