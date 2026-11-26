//! Running NVIDIA's booter_load on the card's SEC2 processor, which puts GSP-RM into
//! the protected region (WPR2) and starts it. Steps as nouveau's
//! `ga102_gsp_booter_ctor`, `nvkm_falcon_fw_boot` with `ga102_flcn_fw_load` /
//! `ga102_flcn_fw_boot` / `gm200_flcn_fw_boot`, and `tu102_gsp_booter_load`.

use alloc::{vec, vec::Vec};
use core::fmt;
use crate::falcon::{self, Clock, Dma, Falcon, Mem, Waited};
use crate::gspfw::{self, FalconLoad};
use crate::nvidia::{self, Mmio};

/// The step that failed, with the values that show it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Parse(gspfw::Error),
    NoFuseRegister { engine_id: u32, ucode_id: u32 },
    NoSignature { fuse_register: u32, fuse: u32, fuse_version: u32, count: u32 },
    DmaBuffer { why: &'static str, phys: u64, len: usize, offset: usize, needed: usize },
    Falcon(falcon::Error),
    Halt { cpuctl: u32, mailbox0: u32, mailbox1: u32, waited: Waited },
    Mailbox { mailbox0: u32, mailbox1: u32 },
}

impl From<gspfw::Error> for Error {
    fn from(e: gspfw::Error) -> Self {
        Error::Parse(e)
    }
}

impl From<falcon::Error> for Error {
    fn from(e: falcon::Error) -> Self {
        Error::Falcon(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Parse(e) => write!(f, "booter: the booter_load file cannot be read: {e}"),
            Error::NoFuseRegister { engine_id, ucode_id } => write!(
                f,
                "booter: engine id {engine_id:#x} and ucode id {ucode_id:#x} name no fuse register (SEC2 is engine bit 0x1, ucode 1 to 16)"
            ),
            Error::NoSignature { fuse_register, fuse, fuse_version, count } => write!(
                f,
                "booter: fuse register {fuse_register:#x} reads {fuse:#010x} (version {fuse_version}), and none of the file's {count} signatures is for it"
            ),
            Error::DmaBuffer { why, phys, len, offset, needed } => write!(
                f,
                "booter: the DMA memory cannot be used: {why}: it is at {phys:#x} with {len:#x} bytes, the booter goes at offset {offset:#x} and needs {needed:#x} bytes; nothing was written to the card"
            ),
            Error::Falcon(e) => write!(f, "booter: on SEC2: {e}"),
            Error::Halt { cpuctl, mailbox0, mailbox1, waited } => write!(
                f,
                "booter: SEC2 did not halt after {waited}: CPUCTL reads {cpuctl:#010x} (bit 4 must set), mailbox 0 = {mailbox0:#010x}, mailbox 1 = {mailbox1:#010x}"
            ),
            Error::Mailbox { mailbox0, mailbox1 } => write!(
                f,
                "booter: SEC2 halted with mailbox 0 = {mailbox0:#010x}, mailbox 1 = {mailbox1:#010x} (mailbox 0 must be 0)"
            ),
        }
    }
}

/// booter_load ready to load: the image with the signature the fuses select patched in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    pub image: Vec<u8>,
    pub load: FalconLoad,
    pub fuse_register: u32,
    pub fuse: u32,
    pub signature: usize,
    pub engine_id: u32,
    pub ucode_id: u32,
}

/// What a successful run left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Done {
    pub mailbox0: u32,
    pub mailbox1: u32,
    pub code_blocks: u32,
    pub data_blocks: u32,
}

/// Parses the file, reads its fuse register and patches in the signature
/// (`ga102_gsp_booter_ctor`, `nvkm_falcon_fw_patch`). Writes nothing.
pub fn prepare(io: &mut impl Mmio, file: &[u8]) -> Result<Prepared, Error> {
    let b = gspfw::booter(file)?;
    let fuse_register = b.fuse_register().ok_or(Error::NoFuseRegister { engine_id: b.engine_id, ucode_id: b.ucode_id })?;
    let fuse = io.read32(fuse_register);
    let signature = b.signature_index(fuse).ok_or(Error::NoSignature {
        fuse_register,
        fuse,
        fuse_version: 32 - fuse.leading_zeros(),
        count: b.signature_count,
    })?;
    let image = b.patched_image(file, signature)?;
    Ok(Prepared { image, load: b.falcon_load(), fuse_register, fuse, signature, engine_id: b.engine_id, ucode_id: b.ucode_id })
}

fn round(offset: u32, size: u32) -> usize {
    offset as usize + (size as usize).div_ceil(256) * 256
}

/// Bytes of DMA memory the transfers read, from `dma_offset` on.
pub fn bytes_needed(prepared: &Prepared) -> usize {
    let l = &prepared.load;
    prepared.image.len().max(round(l.imem_image_offset, l.imem_size)).max(round(l.dmem_image_offset, l.dmem_size))
}

/// Copies the booter into the DMA memory and runs it on SEC2 with the address of
/// GspFwWprMeta in its mailboxes (`tu102_gsp_booter_load`).
pub fn run(io: &mut impl Mmio, clock: &mut impl Clock, dma: &mut impl Dma, dma_offset: usize, prepared: &Prepared, wpr_meta_address: u64) -> Result<Done, Error> {
    let (phys, len, needed) = (dma.phys(), dma.len(), bytes_needed(prepared));
    let fail = |why| Err(Error::DmaBuffer { why, phys, len, offset: dma_offset, needed });
    let Some(base) = phys.checked_add(dma_offset as u64) else { return fail("the address overflows") };
    if base % 256 != 0 {
        return fail("the booter's address is not a multiple of 256");
    }
    if dma_offset.checked_add(needed).is_none_or(|end| end > len) {
        return fail("it is too small");
    }
    if base.checked_add(needed as u64).is_none_or(|end| end > 1 << 49) {
        return fail("the address does not fit the card's 49 bits");
    }
    dma.write(dma_offset, &prepared.image);
    if needed > prepared.image.len() {
        dma.write(dma_offset + prepared.image.len(), &vec![0u8; needed - prepared.image.len()]);
    }

    let f = Falcon(nvidia::SEC2);
    let boot0 = io.read32(nvidia::BOOT_0 as u32);
    f.reset(io, clock, boot0)?;
    f.dma_setup(io);
    let l = &prepared.load;
    let code_blocks = f.transfer(io, clock, Mem::Code, base, l.imem_base, l.imem_image_offset, l.imem_size)?;
    let data_blocks = f.transfer(io, clock, Mem::Data, base, l.dmem_base, l.dmem_image_offset, l.dmem_size)?;
    io.write32(f.0 + falcon::BROM_PARAADDR0, l.signature_dmem_offset);
    io.write32(f.0 + falcon::BROM_ENGIDMASK, prepared.engine_id);
    io.write32(f.0 + falcon::BROM_CURR_UCODE_ID, prepared.ucode_id);
    io.write32(f.0 + falcon::BROM_MOD_SEL, 1);
    io.write32(f.0 + falcon::MAILBOX0, wpr_meta_address as u32);
    io.write32(f.0 + falcon::MAILBOX1, (wpr_meta_address >> 32) as u32);
    io.write32(f.0 + falcon::BOOTVEC, l.boot_addr);
    f.start(io);
    let halted = f.wait_halt(io, clock);
    let (mailbox0, mailbox1) = f.mailboxes(io);
    if let Err((cpuctl, waited)) = halted {
        return Err(Error::Halt { cpuctl, mailbox0, mailbox1, waited });
    }
    if mailbox0 != 0 {
        return Err(Error::Mailbox { mailbox0, mailbox1 });
    }
    Ok(Done { mailbox0, mailbox1, code_blocks, data_blocks })
}
