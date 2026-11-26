//! The card's own ROM (VBIOS): its images and what the driver needs out of them.
//!
//! An NVIDIA card's ROM is a chain of PCI expansion ROM images. The first (PC-AT)
//! image holds the BIT table; the BIT's Falcon data token points to a table of
//! microcodes that lives in the FWSEC images at the end of the chain. One of them is
//! FWSEC, the signed program the driver must run on the card's GSP processor before
//! anything else. This module finds it and prepares the bytes to load.
//!
//! The kernel reads the ROM from the card (BAR0 + `ROM_BAR0_OFFSET`, 32 bits at a
//! time, at most `ROM_MAX_LEN` bytes) and hands the bytes over as a slice. Every
//! read here is checked against that slice: a ROM read from hardware can be garbage.
//!
//! The layouts are facts taken from three sources, named at each structure:
//! Linux nouveau (`nvkm/subdev/bios/`, `nvkm/subdev/gsp/fwsec.c`, `nvkm/falcon/`),
//! NVIDIA's open-gpu-kernel-modules (`src/nvidia/src/kernel/gpu/vbios/`), and Linux
//! nova-core (`vbios.rs`, `firmware/fwsec.rs`), read for the layout only.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use core::fmt;
use core::ops::Range;

/// Where the ROM is read from, behind BAR0 (NV_PROM_DATA; nouveau `shadowrom.c`).
pub const ROM_BAR0_OFFSET: u64 = 0x30_0000;
/// The most ROM there is to read: the window is 1 MiB (nouveau `shadowrom.c`).
pub const ROM_MAX_LEN: usize = 0x10_0000;
/// The mirror of the card's PCI configuration space behind BAR0 (nouveau `pci/gp100.c`).
pub const PCI_CONFIG_BAR0_OFFSET: u64 = 0x08_8000;
/// The register in that mirror whose bit 0 turns the ROM shadow on. nouveau clears
/// the bit before it reads the ROM and sets it afterwards (`pci/base.c`).
pub const ROM_SHADOW_REG: u64 = PCI_CONFIG_BAR0_OFFSET + 0x50;

/// Code types of a ROM image (the PCI data structure's code type byte).
pub const CODE_PCAT: u8 = 0x00;
pub const CODE_EFI: u8 = 0x03;
pub const CODE_NBSI: u8 = 0x70;
pub const CODE_FWSEC: u8 = 0xE0;

/// BIT token ids: the Falcon data ('p') and the BIOS version ('i').
pub const BIT_FALCON_DATA: u8 = 0x70;
pub const BIT_VERSION: u8 = 0x69;

/// Application ids in the PMU lookup table (open-gpu-kernel-modules `kern_vbios.c`).
pub const APP_FWSEC_PROD: u8 = 0x85;
pub const APP_FWSEC_DEBUG: u8 = 0x45;

/// The application interface entry that describes the DMEM mapper.
pub const APPIF_DMEM_MAPPER: u32 = 0x4;
/// The two commands FWSEC is run with: build the FRTS region, and secure boot.
pub const CMD_FRTS: u32 = 0x15;
pub const CMD_SB: u32 = 0x19;

/// Bytes in one FWSEC signature (RSA-3K: 96 words).
pub const SIGNATURE_LEN: usize = 384;
/// Bytes in the two descriptor versions.
pub const DESC_V2_LEN: usize = 60;
pub const DESC_V3_LEN: usize = 44;

/// Where FWSEC leaves its result, behind BAR0 (nouveau `gsp/fwsec.c`): the upper
/// half of the first register is the FRTS error, the lower half of the second is
/// the SB error. Zero is success.
pub const FRTS_ERROR_REG: u64 = 0x1400 + 0x0E * 4;
pub const SB_ERROR_REG: u64 = 0x1400 + 0x15 * 4;
/// The bounds of the protected region (WPR2) FWSEC sets up for FRTS.
pub const WPR2_LO_REG: u64 = 0x1F_A824;
pub const WPR2_HI_REG: u64 = 0x1F_A828;

/// Bytes of the command structures FWSEC reads from its command buffer.
const READ_VBIOS_LEN: usize = 24;
const FRTS_REGION_LEN: usize = 20;
/// Bytes of the DMEM mapper structure, and where its command field is.
const MAPPER_LEN: usize = 64;
const MAPPER_INIT_CMD: usize = 44;
/// No real ROM has more images than this; the walk stops here whatever the ROM says.
const MAX_IMAGES: usize = 32;

/// What was missing or malformed in the ROM, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The bytes end before a structure does.
    Truncated { what: &'static str, offset: usize, len: usize },
    /// There is no ROM image where one must start.
    NoImage { offset: usize, signature: u16 },
    /// A structure is there but its contents cannot be right.
    Malformed { what: &'static str, offset: usize },
    /// Something the driver needs was looked for and not found.
    Missing { what: &'static str, offset: usize },
    /// A pointer read at `offset` leads outside the FWSEC images.
    Pointer { what: &'static str, value: u32, offset: usize },
    /// A structure has a version this module does not handle.
    Version { what: &'static str, version: u32, offset: usize },
    /// No signature in the ROM is for the version burnt into the card's fuses.
    NoSignature { fuse_version: u32, versions: u16 },
    /// The FRTS region does not fit the command's 32-bit page numbers.
    Region { addr: u64, size: u64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated { what, offset, len } => {
                write!(f, "the ROM ends inside {what}: {len} bytes are needed at offset {offset:#x}")
            }
            Error::NoImage { offset, signature } => {
                write!(f, "no ROM image at offset {offset:#x}: it starts with {signature:#06x}, not 0xaa55")
            }
            Error::Malformed { what, offset } => write!(f, "{what} at offset {offset:#x} is malformed"),
            Error::Missing { what, offset } => write!(f, "{what} was not found (looked from offset {offset:#x})"),
            Error::Pointer { what, value, offset } => {
                write!(f, "the pointer to {what} at offset {offset:#x} is {value:#x}, which is outside the FWSEC images")
            }
            Error::Version { what, version, offset } => {
                write!(f, "{what} at offset {offset:#x} has version {version}, which is not supported")
            }
            Error::NoSignature { fuse_version, versions } => {
                write!(f, "the card's fuses ask for signature version {fuse_version}, and the ROM has only versions {versions:#06x}")
            }
            Error::Region { addr, size } => {
                write!(f, "the FRTS region at {addr:#x} of {size:#x} bytes does not fit the command")
            }
        }
    }
}

fn bytes<'a>(rom: &'a [u8], at: usize, len: usize, what: &'static str) -> Result<&'a [u8], Error> {
    at.checked_add(len).and_then(|end| rom.get(at..end)).ok_or(Error::Truncated { what, offset: at, len })
}

fn r8(rom: &[u8], at: usize, what: &'static str) -> Result<u8, Error> {
    rom.get(at).copied().ok_or(Error::Truncated { what, offset: at, len: 1 })
}

fn r16(rom: &[u8], at: usize, what: &'static str) -> Result<u16, Error> {
    let mut v = [0u8; 2];
    v.copy_from_slice(bytes(rom, at, 2, what)?);
    Ok(u16::from_le_bytes(v))
}

fn r32(rom: &[u8], at: usize, what: &'static str) -> Result<u32, Error> {
    let mut v = [0u8; 4];
    v.copy_from_slice(bytes(rom, at, 4, what)?);
    Ok(u32::from_le_bytes(v))
}

/// `base + add`, or the error a read there would give.
fn off(base: usize, add: usize, what: &'static str) -> Result<usize, Error> {
    base.checked_add(add).ok_or(Error::Truncated { what, offset: base, len: add })
}

fn put(buf: &mut [u8], at: usize, src: &[u8], what: &'static str) -> Result<(), Error> {
    let fail = Error::Truncated { what, offset: at, len: src.len() };
    let Some(end) = at.checked_add(src.len()) else { return Err(fail) };
    let Some(dst) = buf.get_mut(at..end) else { return Err(fail) };
    dst.copy_from_slice(src);
    Ok(())
}

fn align256(n: usize) -> Option<usize> {
    n.checked_add(255).map(|v| v & !255)
}

/// Where the ROM images begin in the bytes read. Usually 0. Some cards put an
/// "init from ROM" (IFR) header first, which says where the images are.
/// Layout: nouveau `shadowrom.c`, open-gpu-kernel-modules `kern_vbios_tu102.c`.
pub fn start(rom: &[u8]) -> Result<usize, Error> {
    const IFR: &str = "the IFR header";
    const NVGI: u32 = 0x4947_564E;
    const RFRD: u32 = 0x4452_4652;
    if r32(rom, 0, IFR).ok() != Some(NVGI) {
        return Ok(0);
    }
    let fixed1 = r32(rom, 4, IFR)?;
    let version = (fixed1 >> 8) & 0xFF;
    let (value, at) = match version {
        1 | 2 => {
            let at = ((fixed1 >> 16) & 0x7FFF) as usize + 4;
            (r32(rom, at, IFR)?, at)
        }
        3 => {
            let total = (r32(rom, 8, IFR)? & 0xF_FFFF) as usize;
            // The flash status section is 4096 bytes; the ROM directory follows it.
            let directory = off(r32(rom, total, IFR)? as usize, 4096, IFR)?;
            if r32(rom, directory, "the IFR ROM directory")? != RFRD {
                return Err(Error::Malformed { what: "the IFR ROM directory", offset: directory });
            }
            let at = off(directory, 8, IFR)?;
            (r32(rom, at, "the IFR ROM directory")?, at)
        }
        _ => return Err(Error::Version { what: "the IFR header", version, offset: 0 }),
    };
    if value as usize >= ROM_MAX_LEN {
        return Err(Error::Pointer { what: "the ROM images (from the IFR header)", value, offset: at });
    }
    Ok(value as usize)
}

/// One image of the ROM chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Where the image starts in the ROM bytes.
    pub offset: usize,
    /// Its length in bytes, as the image itself states it.
    pub len: usize,
    /// What kind of code it holds: `CODE_PCAT`, `CODE_EFI`, `CODE_NBSI`, `CODE_FWSEC`.
    pub code_type: u8,
    /// The image says it is the last of the chain.
    pub last: bool,
    pub vendor: u16,
    pub device_id: u16,
    /// Base class, subclass and programming interface, as in configuration space.
    pub class: [u8; 3],
    /// The vendor's revision of the image.
    pub revision: u16,
    /// Where its PCI data structure is in the ROM bytes.
    pub pcir: usize,
    /// Where NVIDIA's extension of that structure is, when the image has one.
    pub npde: Option<usize>,
    /// The stated length runs past the end of the bytes read.
    pub truncated: bool,
}

impl Image {
    pub fn kind(&self) -> &'static str {
        code_type_name(self.code_type)
    }

    /// The image's bytes; fewer than `len` when the ROM was cut short.
    pub fn bytes<'a>(&self, rom: &'a [u8]) -> &'a [u8] {
        let end = self.offset.saturating_add(self.len).min(rom.len());
        rom.get(self.offset..end).unwrap_or(&[])
    }
}

pub fn code_type_name(code_type: u8) -> &'static str {
    match code_type {
        CODE_PCAT => "PC-AT (x86)",
        CODE_EFI => "EFI",
        CODE_NBSI => "NBSI",
        CODE_FWSEC => "FWSEC",
        _ => "unknown type",
    }
}

/// Reads the image that starts at `base`: the ROM header, the PCI data structure
/// it points to, and NVIDIA's extension right after that (aligned to 16 bytes),
/// whose length and last-image flag win over the standard ones.
/// Layout: nouveau `image.c`, `pcir.c`, `npde.c`; the rule for the extension's
/// last-image flag is open-gpu-kernel-modules' (`kern_vbios_tu102.c`).
fn image_at(rom: &[u8], base: usize) -> Result<Image, Error> {
    const HEADER: &str = "a ROM image header";
    const PCIR: &str = "the PCI data structure";
    let signature = r16(rom, base, HEADER)?;
    if !matches!(signature, 0xAA55 | 0xBB77 | 0x4E56) {
        return Err(Error::NoImage { offset: base, signature });
    }
    let pointer = r16(rom, off(base, 0x18, HEADER)?, HEADER)? as usize;
    if pointer == 0 {
        return Err(Error::Malformed { what: "the pointer to the PCI data structure", offset: base + 0x18 });
    }
    let pcir = off(base, pointer, PCIR)?;
    let s = bytes(rom, pcir, 0x18, PCIR)?;
    if !matches!(s.get(..4), Some(b"PCIR") | Some(b"RGIS") | Some(b"NPDS")) {
        return Err(Error::Malformed { what: PCIR, offset: pcir });
    }
    let pcir_len = r16(rom, pcir + 0x0A, PCIR)? as usize;
    let code_type = r8(rom, pcir + 0x14, PCIR)?;
    let stated = r16(rom, pcir + 0x10, PCIR)? as usize * 512;
    let mut len = stated;
    let mut last = r8(rom, pcir + 0x15, PCIR)? & 0x80 != 0;
    let mut npde = None;
    if code_type == CODE_NBSI {
        last = true;
    } else {
        let at = pcir.saturating_add(pcir_len).saturating_add(0x0F) & !0x0F;
        let sub = r16(rom, at.saturating_add(8), "").unwrap_or(0) as usize * 512;
        if bytes(rom, at, 4, "").ok() == Some(b"NPDE") && sub != 0 {
            npde = Some(at);
            len = sub;
            let ext_len = r16(rom, at.saturating_add(6), "").unwrap_or(0);
            match r8(rom, at.saturating_add(0x0A), "") {
                Ok(flag) if ext_len >= 0x0B => last = flag & 0x80 != 0,
                _ if sub < stated => last = false,
                _ => {}
            }
        }
    }
    if len == 0 {
        return Err(Error::Malformed { what: "the image length (it is zero)", offset: pcir + 0x10 });
    }
    Ok(Image {
        offset: base,
        len,
        code_type,
        last,
        vendor: r16(rom, pcir + 4, PCIR)?,
        device_id: r16(rom, pcir + 6, PCIR)?,
        class: [r8(rom, pcir + 0x0F, PCIR)?, r8(rom, pcir + 0x0E, PCIR)?, r8(rom, pcir + 0x0D, PCIR)?],
        revision: r16(rom, pcir + 0x12, PCIR)?,
        pcir,
        npde,
        truncated: base.checked_add(len).is_none_or(|end| end > rom.len()),
    })
}

/// The chain, and why it stopped if it did not end at an image marked last.
fn walk(rom: &[u8]) -> (Vec<Image>, Option<Error>) {
    let mut out = Vec::new();
    let mut base = match start(rom) {
        Ok(base) => base,
        Err(e) => return (out, Some(e)),
    };
    loop {
        let image = match image_at(rom, base) {
            Ok(image) => image,
            Err(e) => return (out, Some(e)),
        };
        let done = image.last || image.truncated || out.len() + 1 >= MAX_IMAGES;
        base = base.saturating_add(image.len);
        out.push(image);
        if done {
            return (out, None);
        }
    }
}

/// The images of the ROM, in order. Empty when the bytes do not start with one.
pub fn images(rom: &[u8]) -> Vec<Image> {
    walk(rom).0
}

/// One token of the BIT table: a named pointer to a block of data in the PC-AT image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitToken {
    pub id: u8,
    pub version: u8,
    /// Bytes of data the token has.
    pub len: u16,
    /// Where the data is in the ROM bytes.
    pub data: usize,
}

/// Where the BIT header is: the bytes FF B8 "BIT" 00, searched for in the PC-AT
/// image (nouveau `base.c` searches the same pattern).
fn find_bit(rom: &[u8], base: &Image) -> Result<usize, Error> {
    const PATTERN: [u8; 6] = [0xFF, 0xB8, b'B', b'I', b'T', 0];
    base.bytes(rom)
        .windows(PATTERN.len())
        .position(|w| w == PATTERN)
        .map(|at| base.offset + at)
        .ok_or(Error::Missing { what: "the BIT header in the PC-AT image", offset: base.offset })
}

/// The BIT tokens. The header says how long it is (byte 8), how long a token is
/// (byte 9) and how many there are (byte 10); a token is an id, a version, a
/// 16-bit length and a 16-bit offset from the start of the PC-AT image.
/// Layout: nouveau `bit.c`, open-gpu-kernel-modules `kern_vbios.c`.
fn bit_tokens(rom: &[u8], base: &Image, bit: usize) -> Result<Vec<BitToken>, Error> {
    const BIT: &str = "the BIT header";
    const TOKEN: &str = "a BIT token";
    let header_len = r8(rom, off(bit, 8, BIT)?, BIT)? as usize;
    let token_len = r8(rom, off(bit, 9, BIT)?, BIT)? as usize;
    let count = r8(rom, off(bit, 10, BIT)?, BIT)? as usize;
    if token_len < 6 || header_len < 12 {
        return Err(Error::Malformed { what: BIT, offset: bit });
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = off(bit, header_len + i * token_len, TOKEN)?;
        out.push(BitToken {
            id: r8(rom, at, TOKEN)?,
            version: r8(rom, at + 1, TOKEN)?,
            len: r16(rom, at + 2, TOKEN)?,
            data: off(base.offset, r16(rom, at + 4, TOKEN)? as usize, TOKEN)?,
        });
    }
    Ok(out)
}

/// The VBIOS version, as nouveau prints it: major, chip, minor, micro, patch
/// (five bytes of the BIT 'i' token; nouveau `base.c`).
pub fn version(rom: &[u8]) -> Option<[u8; 5]> {
    let images = images(rom);
    let base = images.iter().find(|i| i.code_type == CODE_PCAT)?;
    let bit = find_bit(rom, base).ok()?;
    let token = bit_tokens(rom, base, bit).ok()?.into_iter().find(|t| t.id == BIT_VERSION && t.len >= 5)?;
    let b = bytes(rom, token.data, 5, "").ok()?;
    Some([*b.get(3)?, *b.get(2)?, *b.get(1)?, *b.first()?, *b.get(4)?])
}

/// One entry of the PMU lookup table: a microcode and where its descriptor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PmuEntry {
    /// What the microcode is: `APP_FWSEC_PROD` is the one the driver runs.
    pub application: u8,
    pub target: u8,
    /// The pointer as stored: it counts the PC-AT image and the FWSEC images as
    /// one block, whatever lies between them.
    pub pointer: u32,
    /// Where the pointer itself is in the ROM bytes.
    pub at: usize,
}

/// The second descriptor version (before Ampere). It is parsed, but running it
/// needs a separate bootloader that is not in the ROM, so `Fwsec::load` refuses it.
/// Layout: nouveau `gsp/fwsec.c`, open-gpu-kernel-modules `kern_vbios.c` (60 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescV2 {
    pub stored_size: u32,
    pub uncompressed_size: u32,
    pub virtual_entry: u32,
    pub interface_offset: u32,
    pub imem_phys_base: u32,
    pub imem_load_size: u32,
    pub imem_virt_base: u32,
    pub imem_sec_base: u32,
    pub imem_sec_size: u32,
    pub dmem_offset: u32,
    pub dmem_phys_base: u32,
    pub dmem_load_size: u32,
    pub alt_imem_load_size: u32,
    pub alt_dmem_load_size: u32,
}

/// The third descriptor version, the one Ampere and Ada use.
/// Layout: nouveau `gsp/fwsec.c`, open-gpu-kernel-modules `kern_vbios.c` (44 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescV3 {
    /// Bytes of microcode stored after the descriptor.
    pub stored_size: u32,
    /// Where in DMEM the processor's boot ROM expects the signature.
    pub pkc_data_offset: u32,
    /// Where in DMEM the application interface table is.
    pub interface_offset: u32,
    /// Where in the processor's code memory the code is loaded.
    pub imem_phys_base: u32,
    pub imem_load_size: u32,
    pub imem_virt_base: u32,
    /// Where in the processor's data memory the data is loaded.
    pub dmem_phys_base: u32,
    pub dmem_load_size: u32,
    /// The processors the microcode may run on: bit 10 is the GSP.
    pub engine_id_mask: u16,
    /// Names the fuse register that holds the microcode's minimum version (1 to 16).
    pub ucode_id: u8,
    pub signature_count: u8,
    /// One bit per signature in the ROM: the fuse versions they are for.
    pub signature_versions: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Descriptor {
    V2(DescV2),
    V3(DescV3),
}

impl Descriptor {
    pub fn version(&self) -> u8 {
        match self {
            Descriptor::V2(_) => 2,
            Descriptor::V3(_) => 3,
        }
    }

    pub fn imem_load_size(&self) -> u32 {
        match self {
            Descriptor::V2(d) => d.imem_load_size,
            Descriptor::V3(d) => d.imem_load_size,
        }
    }

    pub fn dmem_load_size(&self) -> u32 {
        match self {
            Descriptor::V2(d) => d.dmem_load_size,
            Descriptor::V3(d) => d.dmem_load_size,
        }
    }

    pub fn interface_offset(&self) -> u32 {
        match self {
            Descriptor::V2(d) => d.interface_offset,
            Descriptor::V3(d) => d.interface_offset,
        }
    }

    pub fn signature_count(&self) -> usize {
        match self {
            Descriptor::V2(_) => 0,
            Descriptor::V3(d) => d.signature_count as usize,
        }
    }
}

/// Where a command is patched into FWSEC's data. All offsets are inside DMEM.
/// Layout: nouveau `gsp/fwsec.c` (the application interface header and entries,
/// and the DMEM mapper, version 3), the same in open-gpu-kernel-modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interface {
    /// The DMEM mapper structure (64 bytes); its command field is at +44.
    pub mapper: u32,
    pub mapper_signature: u32,
    pub mapper_version: u16,
    /// The buffer the command's arguments are written to, and its stated size.
    pub cmd_in: u32,
    pub cmd_in_len: u32,
    /// The command the ROM carries before any patching.
    pub init_cmd: u32,
}

/// What FWSEC is asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// Build the FRTS region: `addr` and `size` are in bytes of VRAM, and are
    /// passed to FWSEC in 4 KiB pages.
    Frts { addr: u64, size: u64 },
    /// Secure boot (run again after a suspend).
    Sb,
}

impl Command {
    pub fn code(&self) -> u32 {
        match self {
            Command::Frts { .. } => CMD_FRTS,
            Command::Sb => CMD_SB,
        }
    }
}

/// FWSEC as found in the ROM. Every range is a range of the ROM bytes and has
/// been checked to lie inside them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fwsec {
    /// Where the PC-AT image and the first FWSEC image start.
    pub base_image: usize,
    pub fwsec_image: usize,
    /// Where the BIT header and the PMU lookup table are.
    pub bit: usize,
    pub pmu_table: usize,
    /// The descriptor: where it is, its length (signatures included), its fields.
    pub desc_offset: usize,
    pub desc_len: usize,
    pub desc: Descriptor,
    /// The microcode: everything that follows the descriptor.
    pub image: Range<usize>,
    /// The code and the data inside it.
    pub imem: Range<usize>,
    pub dmem: Range<usize>,
    /// All signatures, `SIGNATURE_LEN` bytes each (empty for version 2).
    pub signatures: Range<usize>,
    pub interface: Interface,
}

/// The lowest version the card's fuses accept, from the raw value of the fuse
/// register: the position of its highest set bit, counted from one; zero if none.
/// (open-gpu-kernel-modules `kernel_gsp_ga100.c`.)
pub fn fuse_version(register: u32) -> u32 {
    32 - register.leading_zeros()
}

impl Fwsec {
    pub fn ucode<'a>(&self, rom: &'a [u8]) -> Option<&'a [u8]> {
        rom.get(self.image.clone())
    }

    pub fn signature<'a>(&self, rom: &'a [u8], index: usize) -> Option<&'a [u8]> {
        if index >= self.desc.signature_count() {
            return None;
        }
        let at = self.signatures.start.checked_add(index.checked_mul(SIGNATURE_LEN)?)?;
        rom.get(at..at.checked_add(SIGNATURE_LEN)?)
    }

    /// The register behind BAR0 that holds the fuse version for this microcode:
    /// one bank of 16 registers per processor, picked by the engine mask.
    /// (nouveau `falcon/ga100.c`; the names are NV_FUSE_OPT_FPF_*_UCODE1_VERSION.)
    pub fn fuse_register(&self) -> Option<u64> {
        let Descriptor::V3(d) = self.desc else { return None };
        let bank = if d.engine_id_mask & 0x0001 != 0 {
            0x82_4140 // SEC2
        } else if d.engine_id_mask & 0x0004 != 0 {
            0x82_4100 // NVDEC
        } else if d.engine_id_mask & 0x0400 != 0 {
            0x82_41C0 // GSP
        } else {
            return None;
        };
        (1..=16).contains(&d.ucode_id).then(|| bank + (d.ucode_id as u64 - 1) * 4)
    }

    /// Which signature to use, given the raw value of `fuse_register`. The ROM
    /// has one signature per set bit of `signature_versions`, lowest bit first;
    /// the one for the fuse version is used, and there must be one.
    /// (open-gpu-kernel-modules `kern_vbios_tu102.c`; nova-core does the same.
    /// nouveau's `ga100_flcn_fw_signature` computes it differently, see the report.)
    pub fn signature_index(&self, fuse_register: u32) -> Result<usize, Error> {
        let version = fuse_version(fuse_register);
        let versions = match self.desc {
            Descriptor::V3(d) => d.signature_versions,
            Descriptor::V2(_) => 0,
        };
        let none = Error::NoSignature { fuse_version: version, versions };
        if version >= 16 || versions & (1 << version) == 0 {
            return Err(none);
        }
        let index = (versions & ((1 << version) - 1)).count_ones() as usize;
        if index < self.desc.signature_count() { Ok(index) } else { Err(none) }
    }

    /// A copy of the microcode with the command written into its data: the
    /// command number into the DMEM mapper, and its arguments into the command
    /// buffer (a "read VBIOS" block, then for FRTS the region in 4 KiB pages).
    /// Values: nouveau `nvkm_gsp_fwsec_patch`.
    pub fn patched(&self, rom: &[u8], command: Command) -> Result<Vec<u8>, Error> {
        const WHAT: &str = "the FWSEC command";
        let mut out = bytes(rom, self.image.start, self.image.len(), "the FWSEC microcode")?.to_vec();
        let dmem = self.dmem.start.saturating_sub(self.image.start);
        let mapper = off(dmem, self.interface.mapper as usize, WHAT)?;
        put(&mut out, off(mapper, MAPPER_INIT_CMD, WHAT)?, &command.code().to_le_bytes(), WHAT)?;

        let mut args = Vec::new();
        for word in [1u32, READ_VBIOS_LEN as u32, 0, 0, 0, 2] {
            args.extend_from_slice(&word.to_le_bytes());
        }
        if let Command::Frts { addr, size } = command {
            let fail = Error::Region { addr, size };
            let page = u32::try_from(addr >> 12).map_err(|_| fail.clone())?;
            let pages = u32::try_from(size >> 12).map_err(|_| fail)?;
            // The last word says the region is in VRAM.
            for word in [1u32, FRTS_REGION_LEN as u32, page, pages, 2] {
                args.extend_from_slice(&word.to_le_bytes());
            }
        }
        put(&mut out, off(dmem, self.interface.cmd_in as usize, WHAT)?, &args, WHAT)?;
        Ok(out)
    }

    /// Everything the Falcon loader needs to run FWSEC on the GSP: the bytes,
    /// with the command and the right signature patched in, and where they go.
    /// `fuse_register` is the raw value read from `Fwsec::fuse_register`.
    pub fn load(&self, rom: &[u8], command: Command, fuse_register: u32) -> Result<Load, Error> {
        let Descriptor::V3(d) = self.desc else {
            return Err(Error::Version { what: "the FWSEC descriptor (it needs a bootloader that is not in the ROM)", version: 2, offset: self.desc_offset });
        };
        let mut out = self.patched(rom, command)?;
        let imem_len = d.imem_load_size as usize;
        let fail = Error::Malformed { what: "the FWSEC descriptor (its sizes)", offset: self.desc_offset };
        let dmem_len = align256(d.dmem_load_size as usize).ok_or(fail.clone())?;
        let total = imem_len.checked_add(dmem_len).ok_or(fail)?;
        if out.len() < total {
            out.resize(total, 0);
        }
        if d.signature_count != 0 {
            let index = self.signature_index(fuse_register)?;
            let signature = self.signature(rom, index).ok_or(Error::Truncated {
                what: "the FWSEC signatures",
                offset: self.signatures.start,
                len: self.signatures.len(),
            })?;
            let at = off(imem_len, d.pkc_data_offset as usize, "the FWSEC signature")?;
            put(&mut out, at, signature, "the place of the FWSEC signature")?;
        }
        Ok(Load {
            bytes: out,
            imem_src: 0,
            imem_dst: d.imem_phys_base,
            imem_len: d.imem_load_size,
            imem_virt: d.imem_virt_base,
            dmem_src: d.imem_load_size,
            dmem_dst: d.dmem_phys_base,
            dmem_len: dmem_len as u32,
            pkc_data_offset: d.pkc_data_offset,
            engine_id_mask: d.engine_id_mask,
            ucode_id: d.ucode_id,
            boot_addr: 0,
        })
    }
}

/// FWSEC ready for the processor, as nouveau sets it up for a version 3
/// descriptor (`nvkm_gsp_fwsec_v3`, `ga102_flcn_fw_load`, `ga102_flcn_fw_boot`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Load {
    /// Code, then data. The loader copies this to memory the card can read (DMA).
    pub bytes: Vec<u8>,
    /// The code: where it is in `bytes`, where it goes in IMEM (as secure code), its length.
    pub imem_src: u32,
    pub imem_dst: u32,
    pub imem_len: u32,
    /// The address the code is linked at (the descriptor's IMEMVirtBase). NVIDIA's
    /// driver tags the code blocks with it and starts there; nouveau starts at
    /// `boot_addr`. The two are the same wherever this is zero.
    pub imem_virt: u32,
    /// The data: where it is in `bytes`, where it goes in DMEM, its length
    /// (rounded up to 256 bytes; `bytes` is padded with zeroes to hold it).
    pub dmem_src: u32,
    pub dmem_dst: u32,
    pub dmem_len: u32,
    /// For the boot ROM's registers: where the signature is in DMEM (BROM_PARAADDR),
    /// the engine mask (BROM_ENGIDMASK) and the microcode id (BROM_CURR_UCODE_ID).
    pub pkc_data_offset: u32,
    pub engine_id_mask: u16,
    pub ucode_id: u8,
    /// Where execution starts.
    pub boot_addr: u32,
}

/// The entries of the PMU lookup table at `table`. The header is a version, the
/// header's length, an entry's length and the number of entries; an entry is an
/// application id, a target id and a 32-bit pointer.
/// Layout: nouveau `pmu.c`, open-gpu-kernel-modules `kern_vbios.c`.
fn pmu_entries(rom: &[u8], table: usize) -> Result<Vec<PmuEntry>, Error> {
    const TABLE: &str = "the PMU lookup table";
    let header_len = r8(rom, off(table, 1, TABLE)?, TABLE)? as usize;
    let entry_len = r8(rom, off(table, 2, TABLE)?, TABLE)? as usize;
    let count = r8(rom, off(table, 3, TABLE)?, TABLE)? as usize;
    if header_len < 4 || entry_len < 6 {
        return Err(Error::Malformed { what: TABLE, offset: table });
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = off(table, header_len + i * entry_len, TABLE)?;
        out.push(PmuEntry {
            application: r8(rom, at, TABLE)?,
            target: r8(rom, at + 1, TABLE)?,
            pointer: r32(rom, at + 2, TABLE)?,
            at: at + 2,
        });
    }
    Ok(out)
}

/// Finds the DMEM mapper through the application interface table at
/// `interface_offset` in DMEM. `dmem` is the range of the data in the ROM bytes.
fn interface(rom: &[u8], dmem: &Range<usize>, interface_offset: u32) -> Result<Interface, Error> {
    const TABLE: &str = "the FWSEC application interface table";
    const MAPPER: &str = "the FWSEC DMEM mapper";
    let data = rom.get(..dmem.end).ok_or(Error::Truncated { what: TABLE, offset: dmem.start, len: dmem.len() })?;
    let table = off(dmem.start, interface_offset as usize, TABLE)?;
    let version = r8(data, table, TABLE)?;
    if version != 1 {
        return Err(Error::Version { what: TABLE, version: version as u32, offset: table });
    }
    let header_len = r8(data, table + 1, TABLE)? as usize;
    let entry_len = r8(data, table + 2, TABLE)? as usize;
    let count = r8(data, table + 3, TABLE)? as usize;
    if header_len < 4 || entry_len < 8 {
        return Err(Error::Malformed { what: TABLE, offset: table });
    }
    for i in 0..count {
        let at = off(table, header_len + i * entry_len, TABLE)?;
        if r32(data, at, TABLE)? != APPIF_DMEM_MAPPER {
            continue;
        }
        let base = r32(data, at + 4, TABLE)?;
        let mapper = off(dmem.start, base as usize, MAPPER)?;
        bytes(data, mapper, MAPPER_LEN, MAPPER)?;
        let cmd_in = r32(data, mapper + 8, MAPPER)?;
        // The FRTS command is the longer of the two: it must fit in the data.
        let buffer = off(dmem.start, cmd_in as usize, "the FWSEC command buffer")?;
        bytes(data, buffer, READ_VBIOS_LEN + FRTS_REGION_LEN, "the FWSEC command buffer")?;
        return Ok(Interface {
            mapper: base,
            mapper_signature: r32(data, mapper, MAPPER)?,
            mapper_version: r16(data, mapper + 4, MAPPER)?,
            cmd_in,
            cmd_in_len: r32(data, mapper + 12, MAPPER)?,
            init_cmd: r32(data, mapper + MAPPER_INIT_CMD, MAPPER)?,
        });
    }
    Err(Error::Missing { what: "the DMEM mapper in the FWSEC application interface table", offset: table })
}

/// FWSEC, found the way the sources find it: the PC-AT image's BIT table, its
/// Falcon data token (version 2, a 32-bit pointer), the PMU lookup table that
/// points to, the entry for `APP_FWSEC_PROD`, and the descriptor that entry
/// points to, with the microcode right after it.
///
/// The two pointers count the PC-AT image and the FWSEC images as one block:
/// the PC-AT image's length is taken off and the rest is an offset from the
/// first FWSEC image (nouveau `nvbios_addr`; open-gpu-kernel-modules
/// `s_locateExpansionRoms`).
pub fn fwsec(rom: &[u8]) -> Result<Fwsec, Error> {
    let (images, problem) = walk(rom);
    let from = images.first().map_or(0, |i| i.offset);
    let Some(base) = images.iter().find(|i| i.code_type == CODE_PCAT) else {
        return Err(problem.unwrap_or(Error::Missing { what: "a PC-AT image (code type 0x00)", offset: from }));
    };
    let Some(first) = images.iter().find(|i| i.code_type == CODE_FWSEC) else {
        return Err(problem.unwrap_or(Error::Missing { what: "an FWSEC image (code type 0xe0)", offset: from }));
    };
    // The FWSEC images run to the end of the chain; nothing is read past it.
    let end = images.last().map_or(0, |i| i.offset.saturating_add(i.len)).min(rom.len());
    let sect = rom.get(..end).unwrap_or(rom);
    let resolve = |what: &'static str, value: u32, at: usize| {
        (value as usize)
            .checked_sub(base.len)
            .and_then(|rest| first.offset.checked_add(rest))
            .filter(|target| *target < end)
            .ok_or(Error::Pointer { what, value, offset: at })
    };

    let bit = find_bit(rom, base)?;
    let token = bit_tokens(rom, base, bit)?
        .into_iter()
        .find(|t| t.id == BIT_FALCON_DATA)
        .ok_or(Error::Missing { what: "the Falcon data token (0x70) in the BIT table", offset: bit })?;
    if token.version != 2 {
        return Err(Error::Version { what: "the Falcon data token", version: token.version as u32, offset: token.data });
    }
    if token.len < 4 {
        return Err(Error::Malformed { what: "the Falcon data token (shorter than its pointer)", offset: token.data });
    }
    let pointer = r32(base.bytes(rom), token.data.saturating_sub(base.offset), "the Falcon data")
        .map_err(|_| Error::Truncated { what: "the Falcon data", offset: token.data, len: 4 })?;
    let pmu_table = resolve("the PMU lookup table", pointer, token.data)?;
    let entry = pmu_entries(sect, pmu_table)?
        .into_iter()
        .find(|e| e.application == APP_FWSEC_PROD)
        .ok_or(Error::Missing { what: "the FWSEC application (0x85) in the PMU lookup table", offset: pmu_table })?;
    let desc_offset = resolve("the FWSEC descriptor", entry.pointer, entry.at)?;

    const DESC: &str = "the FWSEC descriptor";
    const UCODE: &str = "the FWSEC microcode";
    // The first word: bit 0 says a version is there, bits 8..16 are the version,
    // the upper half is the descriptor's length with its signatures.
    let header = r32(sect, desc_offset, DESC)?;
    if header & 1 == 0 {
        return Err(Error::Malformed { what: "the FWSEC descriptor (it carries no version)", offset: desc_offset });
    }
    let desc_version = (header >> 8) & 0xFF;
    let desc_len = (header >> 16) as usize;
    let unsupported = Error::Version { what: DESC, version: desc_version, offset: desc_offset };
    let field = |i: usize| r32(sect, desc_offset + 4 * i, DESC);
    let start = off(desc_offset, desc_len, DESC)?;

    let (desc, imem, dmem, signatures) = match desc_version {
        3 if desc_len >= DESC_V3_LEN => {
            bytes(sect, desc_offset, DESC_V3_LEN, DESC)?;
            let d = DescV3 {
                stored_size: field(1)?,
                pkc_data_offset: field(2)?,
                interface_offset: field(3)?,
                imem_phys_base: field(4)?,
                imem_load_size: field(5)?,
                imem_virt_base: field(6)?,
                dmem_phys_base: field(7)?,
                dmem_load_size: field(8)?,
                engine_id_mask: r16(sect, desc_offset + 36, DESC)?,
                ucode_id: r8(sect, desc_offset + 38, DESC)?,
                signature_count: r8(sect, desc_offset + 39, DESC)?,
                signature_versions: r16(sect, desc_offset + 40, DESC)?,
            };
            let imem = start..off(start, d.imem_load_size as usize, UCODE)?;
            let dmem = imem.end..off(imem.end, d.dmem_load_size as usize, UCODE)?;
            let sig_len = d.signature_count as usize * SIGNATURE_LEN;
            if sig_len > desc_len - DESC_V3_LEN {
                return Err(Error::Malformed { what: "the FWSEC descriptor (its signatures do not fit in it)", offset: desc_offset });
            }
            let sig_end = (d.pkc_data_offset as usize).checked_add(SIGNATURE_LEN);
            if d.signature_count != 0 && sig_end.is_none_or(|end| end > d.dmem_load_size as usize) {
                return Err(Error::Malformed { what: "the FWSEC descriptor (the signature's place is outside the data)", offset: desc_offset });
            }
            let signatures = desc_offset + DESC_V3_LEN..desc_offset + DESC_V3_LEN + sig_len;
            (Descriptor::V3(d), imem, dmem, signatures)
        }
        2 if desc_len >= DESC_V2_LEN => {
            bytes(sect, desc_offset, DESC_V2_LEN, DESC)?;
            let d = DescV2 {
                stored_size: field(1)?,
                uncompressed_size: field(2)?,
                virtual_entry: field(3)?,
                interface_offset: field(4)?,
                imem_phys_base: field(5)?,
                imem_load_size: field(6)?,
                imem_virt_base: field(7)?,
                imem_sec_base: field(8)?,
                imem_sec_size: field(9)?,
                dmem_offset: field(10)?,
                dmem_phys_base: field(11)?,
                dmem_load_size: field(12)?,
                alt_imem_load_size: field(13)?,
                alt_dmem_load_size: field(14)?,
            };
            let imem = start..off(start, d.imem_load_size as usize, UCODE)?;
            let data = off(start, d.dmem_offset as usize, UCODE)?;
            let dmem = data..off(data, d.dmem_load_size as usize, UCODE)?;
            (Descriptor::V2(d), imem, dmem, start..start)
        }
        _ => return Err(unsupported),
    };
    let image = start..imem.end.max(dmem.end);
    bytes(sect, image.start, image.len(), UCODE)?;
    bytes(sect, signatures.start, signatures.len(), "the FWSEC signatures")?;
    let interface = interface(sect, &dmem, desc.interface_offset())?;

    Ok(Fwsec {
        base_image: base.offset,
        fwsec_image: first.offset,
        bit,
        pmu_table,
        desc_offset,
        desc_len,
        desc,
        image,
        imem,
        dmem,
        signatures,
        interface,
    })
}

/// A few plain lines about the ROM for the boot report.
pub fn describe(rom: &[u8]) -> Vec<String> {
    let (images, problem) = walk(rom);
    let mut out = vec![format!("VBIOS: {} bytes read, {} image(s)", rom.len(), images.len())];
    if let Some(first) = images.first().filter(|i| i.offset != 0) {
        out.push(format!("the images begin at {:#x}, after an IFR header", first.offset));
    }
    for (n, i) in images.iter().enumerate() {
        out.push(format!(
            "image {n} at {:#x}: {}, {} bytes, {:04X}:{:04X}{}{}",
            i.offset,
            i.kind(),
            i.len,
            i.vendor,
            i.device_id,
            if i.last { ", last" } else { "" },
            if i.truncated { ", cut short by the end of the bytes read" } else { "" },
        ));
    }
    if let Some(problem) = problem {
        out.push(format!("the image chain stops: {problem}"));
    }
    if let Some(v) = version(rom) {
        out.push(format!("VBIOS version {:02x}.{:02x}.{:02x}.{:02x}.{:02x}", v[0], v[1], v[2], v[3], v[4]));
    }
    match fwsec(rom) {
        Ok(f) => {
            out.push(format!(
                "FWSEC found: descriptor version {} at {:#x}, code {} bytes, data {} bytes, {} signature(s) of {} bytes",
                f.desc.version(),
                f.desc_offset,
                f.imem.len(),
                f.dmem.len(),
                f.desc.signature_count(),
                SIGNATURE_LEN,
            ));
            if let Descriptor::V3(d) = f.desc {
                out.push(format!(
                    "FWSEC: engine mask {:#06x}, microcode id {}, signature versions {:#06x}, command buffer {} bytes",
                    d.engine_id_mask, d.ucode_id, d.signature_versions, f.interface.cmd_in_len,
                ));
            }
        }
        Err(e) => out.push(format!("FWSEC not found: {e}")),
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn w16(rom: &mut [u8], at: usize, v: u16) {
        rom[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn w32(rom: &mut [u8], at: usize, v: u32) {
        rom[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn g32(rom: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(rom[at..at + 4].try_into().unwrap())
    }

    /// One ROM image of `blocks` 512-byte blocks: the header, a PCI data structure
    /// at 0x40 and NVIDIA's extension at 0x60. The standard structure claims
    /// `claimed` blocks and "last"; the extension has the truth, as on real cards.
    fn image(blocks: u16, claimed: u16, code_type: u8, last: bool) -> Vec<u8> {
        let mut v = vec![0u8; blocks as usize * 512];
        w16(&mut v, 0, 0xAA55);
        w16(&mut v, 0x18, 0x40);
        v[0x40..0x44].copy_from_slice(b"PCIR");
        w16(&mut v, 0x44, 0x10DE);
        w16(&mut v, 0x46, 0x2786);
        w16(&mut v, 0x4A, 0x18);
        v[0x4C] = 3;
        v[0x4D..0x50].copy_from_slice(&[0x00, 0x00, 0x03]);
        w16(&mut v, 0x50, claimed);
        w16(&mut v, 0x52, 0x0001);
        v[0x54] = code_type;
        v[0x55] = 0x80;
        v[0x60..0x64].copy_from_slice(b"NPDE");
        w16(&mut v, 0x64, 0x0101);
        w16(&mut v, 0x66, 0x14);
        w16(&mut v, 0x68, blocks);
        v[0x6A] = if last { 0x80 } else { 0 };
        v
    }

    // The layout of the hand-built ROM. Offsets with a part's name are inside that part.
    const BASE_LEN: usize = 0x400;
    const EFI_LEN: usize = 0x200;
    const FW_A: usize = BASE_LEN + EFI_LEN;
    const FW_A_LEN: usize = 0x200;
    const FW_B: usize = FW_A + FW_A_LEN;
    const FW_B_LEN: usize = 0x800;
    const BIT: usize = 0x100;
    const TABLE_IN_A: usize = 0x80;
    const DESC_IN_B: usize = 0x80;
    const IMEM_LEN: usize = 0x100;
    const DMEM_LEN: usize = 0x2F0;
    const IFACE: usize = 0x10;
    const PKC: usize = 0x40;
    const MAPPER: usize = 0x1C0;
    const CMD_IN: usize = 0x200;

    /// FWSEC's data as the ROM carries it: the interface table with two entries
    /// (the second is the DMEM mapper), the mapper, and an empty command buffer.
    fn dmem() -> Vec<u8> {
        let mut d: Vec<u8> = (0..DMEM_LEN).map(|i| 0x40 | (i % 7) as u8).collect();
        d[IFACE..IFACE + 4].copy_from_slice(&[1, 4, 8, 2]);
        w32(&mut d, IFACE + 4, 1);
        w32(&mut d, IFACE + 8, 0);
        w32(&mut d, IFACE + 12, APPIF_DMEM_MAPPER);
        w32(&mut d, IFACE + 16, MAPPER as u32);
        d[MAPPER..MAPPER + 64].fill(0);
        w32(&mut d, MAPPER, 0x5041_4D44);
        w16(&mut d, MAPPER + 4, 3);
        w16(&mut d, MAPPER + 6, 64);
        w32(&mut d, MAPPER + 8, CMD_IN as u32);
        w32(&mut d, MAPPER + 12, 0x40);
        d
    }

    /// A PC-AT image with the BIT, an EFI image, and two FWSEC images: the PMU
    /// table in the first, the descriptor (of the given version) with its
    /// signatures and microcode in the second.
    pub(crate) fn rom(desc_version: u8) -> Vec<u8> {
        // The PC-AT image claims the whole ROM in its standard structure.
        let mut base = image(2, 9, CODE_PCAT, false);
        base[BIT..BIT + 6].copy_from_slice(&[0xFF, 0xB8, b'B', b'I', b'T', 0]);
        w16(&mut base, BIT + 6, 0x0100);
        base[BIT + 8..BIT + 11].copy_from_slice(&[12, 6, 3]);
        let tokens = [(BIT_VERSION, 1u8, 5u16, 0x180u16), (0x42, 1, 8, 0x1A0), (BIT_FALCON_DATA, 2, 4, 0x190)];
        for (n, (id, version, len, at)) in tokens.into_iter().enumerate() {
            let t = BIT + 12 + 6 * n;
            base[t] = id;
            base[t + 1] = version;
            w16(&mut base, t + 2, len);
            w16(&mut base, t + 4, at);
        }
        base[0x180..0x185].copy_from_slice(&[0x12, 0x00, 0x04, 0x95, 0x34]);
        // Both pointers skip the EFI image: they count from the PC-AT image's length.
        w32(&mut base, 0x190, (BASE_LEN + TABLE_IN_A) as u32);

        let mut a = image(1, 1, CODE_FWSEC, false);
        a[TABLE_IN_A..TABLE_IN_A + 6].copy_from_slice(&[1, 6, 6, 3, desc_version, 44]);
        let entries = [(0x05u8, 0x1234u32), (APP_FWSEC_DEBUG, 0x5678), (APP_FWSEC_PROD, (BASE_LEN + FW_A_LEN + DESC_IN_B) as u32)];
        for (n, (app, pointer)) in entries.into_iter().enumerate() {
            let e = TABLE_IN_A + 6 + 6 * n;
            a[e] = app;
            a[e + 1] = 7;
            w32(&mut a, e + 2, pointer);
        }

        let mut b = image(4, 4, CODE_FWSEC, true);
        let d = DESC_IN_B;
        let desc_len = if desc_version == 3 { DESC_V3_LEN + 2 * SIGNATURE_LEN } else { DESC_V2_LEN };
        w32(&mut b, d, 1 | (desc_version as u32) << 8 | (desc_len as u32) << 16);
        if desc_version == 3 {
            let fields = [0x400, PKC as u32, IFACE as u32, 0x1000, IMEM_LEN as u32, 0x2000, 0x3000, DMEM_LEN as u32];
            for (n, f) in fields.into_iter().enumerate() {
                w32(&mut b, d + 4 + 4 * n, f);
            }
            w16(&mut b, d + 36, 0x0400);
            b[d + 38] = 2;
            b[d + 39] = 2;
            w16(&mut b, d + 40, 0b101);
            b[d + 44..d + 44 + SIGNATURE_LEN].fill(0xA0);
            b[d + 44 + SIGNATURE_LEN..d + 44 + 2 * SIGNATURE_LEN].fill(0xA1);
        } else {
            let fields = [0x400, 0x400, 0x10, IFACE as u32, 0x1000, IMEM_LEN as u32, 0x2000, 0x80, 0x80, IMEM_LEN as u32, 0x3000, DMEM_LEN as u32, 0, 0];
            for (n, f) in fields.into_iter().enumerate() {
                w32(&mut b, d + 4 + 4 * n, f);
            }
        }
        let code = d + desc_len;
        b[code..code + IMEM_LEN].fill(0xC0);
        b[code + IMEM_LEN..code + IMEM_LEN + DMEM_LEN].copy_from_slice(&dmem());

        let mut out = base;
        out.extend(image(1, 1, CODE_EFI, false));
        out.extend(a);
        out.extend(b);
        assert_eq!(out.len(), FW_B + FW_B_LEN);
        out
    }

    #[test]
    fn walks_the_images() {
        let rom = rom(3);
        let found = images(&rom);
        let seen: Vec<_> = found.iter().map(|i| (i.offset, i.len, i.code_type, i.last, i.truncated)).collect();
        assert_eq!(
            seen,
            [
                (0, BASE_LEN, CODE_PCAT, false, false),
                (BASE_LEN, EFI_LEN, CODE_EFI, false, false),
                (FW_A, FW_A_LEN, CODE_FWSEC, false, false),
                (FW_B, FW_B_LEN, CODE_FWSEC, true, false),
            ]
        );
        for i in &found {
            assert_eq!((i.vendor, i.device_id, i.class, i.revision), (0x10DE, 0x2786, [3, 0, 0], 1));
            assert_eq!((i.pcir, i.npde), (i.offset + 0x40, Some(i.offset + 0x60)));
            assert_eq!(i.bytes(&rom).len(), i.len);
        }
        assert_eq!((found[0].kind(), found[1].kind(), found[3].kind()), ("PC-AT (x86)", "EFI", "FWSEC"));
        assert_eq!(code_type_name(0x55), "unknown type");
    }

    #[test]
    fn without_the_extension_the_standard_structure_decides() {
        let mut one = image(2, 2, CODE_PCAT, false);
        one[0x60..0x64].fill(0);
        let found = images(&one);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].len, found[0].last, found[0].npde), (0x400, true, None));
        // An extension too short to hold a last flag: a shorter sub-image is not the last.
        let mut rom = image(1, 2, CODE_PCAT, true);
        w16(&mut rom, 0x66, 0x0A);
        rom.extend(image(1, 1, CODE_NBSI, false));
        let found = images(&rom);
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].len, found[0].last), (0x200, false));
        // An NBSI image always ends the chain.
        assert_eq!((found[1].code_type, found[1].last), (CODE_NBSI, true));
    }

    #[test]
    fn finds_fwsec_and_reads_its_descriptor() {
        let rom = rom(3);
        let f = fwsec(&rom).unwrap();
        let desc = FW_B + DESC_IN_B;
        let code = desc + DESC_V3_LEN + 2 * SIGNATURE_LEN;
        assert_eq!((f.base_image, f.fwsec_image, f.bit, f.pmu_table), (0, FW_A, BIT, FW_A + TABLE_IN_A));
        assert_eq!((f.desc_offset, f.desc_len), (desc, DESC_V3_LEN + 2 * SIGNATURE_LEN));
        assert_eq!(
            f.desc,
            Descriptor::V3(DescV3 {
                stored_size: 0x400,
                pkc_data_offset: PKC as u32,
                interface_offset: IFACE as u32,
                imem_phys_base: 0x1000,
                imem_load_size: IMEM_LEN as u32,
                imem_virt_base: 0x2000,
                dmem_phys_base: 0x3000,
                dmem_load_size: DMEM_LEN as u32,
                engine_id_mask: 0x0400,
                ucode_id: 2,
                signature_count: 2,
                signature_versions: 0b101,
            })
        );
        assert_eq!((f.desc.version(), f.desc.signature_count()), (3, 2));
        assert_eq!((f.desc.imem_load_size(), f.desc.dmem_load_size(), f.desc.interface_offset()), (0x100, 0x2F0, 0x10));
        assert_eq!(f.imem, code..code + IMEM_LEN);
        assert_eq!(f.dmem, code + IMEM_LEN..code + IMEM_LEN + DMEM_LEN);
        assert_eq!(f.image, code..code + IMEM_LEN + DMEM_LEN);
        assert_eq!(f.signatures, desc + 44..desc + 44 + 2 * SIGNATURE_LEN);
        assert_eq!(
            f.interface,
            Interface { mapper: MAPPER as u32, mapper_signature: 0x5041_4D44, mapper_version: 3, cmd_in: CMD_IN as u32, cmd_in_len: 0x40, init_cmd: 0 }
        );
        assert_eq!(f.ucode(&rom).unwrap().len(), IMEM_LEN + DMEM_LEN);
        assert!(f.signature(&rom, 0).unwrap().iter().all(|b| *b == 0xA0));
        assert!(f.signature(&rom, 1).unwrap().iter().all(|b| *b == 0xA1));
        assert_eq!(f.signature(&rom, 2), None);
        // Engine mask bit 10 is the GSP's bank of fuse registers; microcode id 2 is the second.
        assert_eq!(f.fuse_register(), Some(0x82_41C4));
        assert_eq!(version(&rom), Some([0x95, 0x04, 0x00, 0x12, 0x34]));
    }

    #[test]
    fn picks_the_signature_for_the_fuse_version() {
        let rom = rom(3);
        let f = fwsec(&rom).unwrap();
        assert_eq!((fuse_version(0), fuse_version(1), fuse_version(0b10), fuse_version(0b111)), (0, 1, 2, 3));
        // The ROM signs versions 0 and 2 (bits 0 and 2), in that order.
        assert_eq!(f.signature_index(0), Ok(0));
        assert_eq!(f.signature_index(0b10), Ok(1));
        assert_eq!(f.signature_index(0b11), Ok(1));
        assert_eq!(f.signature_index(1), Err(Error::NoSignature { fuse_version: 1, versions: 0b101 }));
        assert_eq!(f.signature_index(0xFFFF_FFFF), Err(Error::NoSignature { fuse_version: 32, versions: 0b101 }));
    }

    #[test]
    fn patches_the_frts_command_and_the_signature() {
        let rom = rom(3);
        let f = fwsec(&rom).unwrap();
        let load = f.load(&rom, Command::Frts { addr: 0x2_FFE0_0000, size: 0x10_0000 }, 0b10).unwrap();
        // The data is rounded up to 256 bytes and the buffer padded with zeroes.
        assert_eq!(load.bytes.len(), IMEM_LEN + 0x300);
        assert!(load.bytes[IMEM_LEN + DMEM_LEN..].iter().all(|b| *b == 0));
        assert_eq!((load.imem_src, load.imem_dst, load.imem_len), (0, 0x1000, 0x100));
        assert_eq!((load.dmem_src, load.dmem_dst, load.dmem_len), (0x100, 0x3000, 0x300));
        assert_eq!((load.pkc_data_offset, load.engine_id_mask, load.ucode_id, load.boot_addr), (PKC as u32, 0x0400, 2, 0));

        let d = &load.bytes[IMEM_LEN..];
        assert_eq!(g32(d, MAPPER + 44), CMD_FRTS);
        let words: Vec<u32> = (0..11).map(|n| g32(d, CMD_IN + 4 * n)).collect();
        assert_eq!(words, [1, 24, 0, 0, 0, 2, 1, 20, 0x2F_FE00, 0x100, 2]);
        // Fuse version 2 takes the second signature.
        assert!(d[PKC..PKC + SIGNATURE_LEN].iter().all(|b| *b == 0xA1));

        // Nothing else changed: the code, and the data outside the three patches.
        let before = f.ucode(&rom).unwrap();
        assert_eq!(&load.bytes[..IMEM_LEN], &before[..IMEM_LEN]);
        let patched = [PKC..PKC + SIGNATURE_LEN, MAPPER + 44..MAPPER + 48, CMD_IN..CMD_IN + 44];
        for i in 0..DMEM_LEN {
            if !patched.iter().any(|r| r.contains(&i)) {
                assert_eq!(d[i], before[IMEM_LEN + i], "data byte {i:#x}");
            }
        }
    }

    #[test]
    fn patches_the_sb_command() {
        let rom = rom(3);
        let f = fwsec(&rom).unwrap();
        let load = f.load(&rom, Command::Sb, 0).unwrap();
        let d = &load.bytes[IMEM_LEN..];
        assert_eq!(g32(d, MAPPER + 44), CMD_SB);
        let words: Vec<u32> = (0..6).map(|n| g32(d, CMD_IN + 4 * n)).collect();
        assert_eq!(words, [1, 24, 0, 0, 0, 2]);
        // SB has no region: the bytes after the first block stay as the ROM has them.
        assert_eq!(&d[CMD_IN + 24..CMD_IN + 44], &dmem()[CMD_IN + 24..CMD_IN + 44]);
        assert!(d[PKC..PKC + SIGNATURE_LEN].iter().all(|b| *b == 0xA0));

        assert_eq!(f.load(&rom, Command::Sb, 1), Err(Error::NoSignature { fuse_version: 1, versions: 0b101 }));
        let far = Command::Frts { addr: 1 << 44, size: 0x10_0000 };
        assert_eq!(f.load(&rom, far, 0), Err(Error::Region { addr: 1 << 44, size: 0x10_0000 }));
    }

    #[test]
    fn reads_the_second_descriptor_version_and_refuses_to_load_it() {
        let rom = rom(2);
        let f = fwsec(&rom).unwrap();
        let code = FW_B + DESC_IN_B + DESC_V2_LEN;
        let Descriptor::V2(d) = f.desc else { panic!("not version 2") };
        assert_eq!((d.stored_size, d.uncompressed_size, d.virtual_entry, d.interface_offset), (0x400, 0x400, 0x10, IFACE as u32));
        assert_eq!((d.imem_phys_base, d.imem_load_size, d.imem_virt_base, d.imem_sec_base, d.imem_sec_size), (0x1000, 0x100, 0x2000, 0x80, 0x80));
        assert_eq!((d.dmem_offset, d.dmem_phys_base, d.dmem_load_size), (0x100, 0x3000, DMEM_LEN as u32));
        assert_eq!((d.alt_imem_load_size, d.alt_dmem_load_size), (0, 0));
        assert_eq!((f.desc.version(), f.desc.signature_count(), f.desc_len), (2, 0, DESC_V2_LEN));
        assert_eq!((f.imem.clone(), f.dmem.clone()), (code..code + IMEM_LEN, code + IMEM_LEN..code + IMEM_LEN + DMEM_LEN));
        assert!(f.signatures.is_empty());
        assert_eq!(f.fuse_register(), None);
        // The command can still be patched in; only the loading is not ours to do.
        let bytes = f.patched(&rom, Command::Sb).unwrap();
        assert_eq!(g32(&bytes, IMEM_LEN + MAPPER + 44), CMD_SB);
        let refused = f.load(&rom, Command::Sb, 0).unwrap_err();
        assert!(matches!(refused, Error::Version { version: 2, .. }));
        assert!(refused.to_string().contains("bootloader"));
    }

    #[test]
    fn skips_an_ifr_header() {
        let body = rom(3);
        // Version 3: the total size leads to the flash status offset, the ROM
        // directory is 4096 bytes after that, and its third word is where the images are.
        let mut v3 = vec![0u8; 0x1200];
        v3[0..4].copy_from_slice(b"NVGI");
        w32(&mut v3, 4, 3 << 8);
        w32(&mut v3, 8, 0x20);
        w32(&mut v3, 0x20, 0x40);
        v3[0x1040..0x1044].copy_from_slice(b"RFRD");
        w32(&mut v3, 0x1048, 0x1200);
        v3.extend(&body);
        assert_eq!(start(&v3), Ok(0x1200));
        assert_eq!(images(&v3).iter().map(|i| i.offset).collect::<Vec<_>>(), [0x1200, 0x1600, 0x1800, 0x1A00]);
        let f = fwsec(&v3).unwrap();
        assert_eq!((f.bit, f.desc_offset), (0x1200 + BIT, 0x1200 + FW_B + DESC_IN_B));
        assert!(describe(&v3)[1].contains("0x1200"));

        // Versions 1 and 2: the offset is the word 4 bytes after the fixed data.
        let mut v1 = vec![0u8; 0x200];
        v1[0..4].copy_from_slice(b"NVGI");
        w32(&mut v1, 4, 1 << 8 | 0x10 << 16);
        w32(&mut v1, 0x14, 0x200);
        v1.extend(&body);
        assert_eq!(start(&v1), Ok(0x200));
        assert!(fwsec(&v1).is_ok());

        w32(&mut v1, 4, 9 << 8);
        assert_eq!(start(&v1), Err(Error::Version { what: "the IFR header", version: 9, offset: 0 }));
        assert_eq!(start(&body), Ok(0));
    }

    #[test]
    fn says_what_is_wrong_and_where() {
        let good = rom(3);

        let mut r = good.clone();
        r[BIT + 2] = b'X';
        assert_eq!(fwsec(&r), Err(Error::Missing { what: "the BIT header in the PC-AT image", offset: 0 }));

        let mut r = good.clone();
        r[BIT + 12 + 12] = 0x71;
        let e = fwsec(&r).unwrap_err();
        assert_eq!(e, Error::Missing { what: "the Falcon data token (0x70) in the BIT table", offset: BIT });
        assert_eq!(e.to_string(), "the Falcon data token (0x70) in the BIT table was not found (looked from offset 0x100)");

        let mut r = good.clone();
        r[BIT + 12 + 13] = 1;
        assert_eq!(fwsec(&r), Err(Error::Version { what: "the Falcon data token", version: 1, offset: 0x190 }));

        // A pointer into the PC-AT image itself, and one past the end of the ROM.
        let mut r = good.clone();
        w32(&mut r, 0x190, 0x80);
        let e = fwsec(&r).unwrap_err();
        assert_eq!(e, Error::Pointer { what: "the PMU lookup table", value: 0x80, offset: 0x190 });
        assert_eq!(e.to_string(), "the pointer to the PMU lookup table at offset 0x190 is 0x80, which is outside the FWSEC images");
        w32(&mut r, 0x190, 0x10_0000);
        assert!(matches!(fwsec(&r), Err(Error::Pointer { value: 0x10_0000, .. })));

        let mut r = good.clone();
        r[FW_A + TABLE_IN_A + 6 + 12] = 0x86;
        assert_eq!(fwsec(&r), Err(Error::Missing { what: "the FWSEC application (0x85) in the PMU lookup table", offset: FW_A + TABLE_IN_A }));

        let desc = FW_B + DESC_IN_B;
        let mut r = good.clone();
        r[desc + 1] = 4;
        let e = fwsec(&r).unwrap_err();
        assert_eq!(e, Error::Version { what: "the FWSEC descriptor", version: 4, offset: desc });
        assert_eq!(e.to_string(), "the FWSEC descriptor at offset 0x880 has version 4, which is not supported");

        let mut r = good.clone();
        r[desc] = 0;
        assert!(matches!(fwsec(&r), Err(Error::Malformed { offset, .. }) if offset == desc));

        // More signatures than the descriptor has room for.
        let mut r = good.clone();
        r[desc + 39] = 3;
        assert!(matches!(fwsec(&r), Err(Error::Malformed { offset, .. }) if offset == desc));

        // Data that would run past the end of the ROM.
        let mut r = good.clone();
        w32(&mut r, desc + 32, 0x1000);
        assert!(matches!(fwsec(&r), Err(Error::Truncated { what: "the FWSEC microcode", .. })));

        // No DMEM mapper among the interface entries.
        let data = desc + DESC_V3_LEN + 2 * SIGNATURE_LEN + IMEM_LEN;
        let mut r = good.clone();
        w32(&mut r, data + IFACE + 12, 5);
        assert_eq!(fwsec(&r), Err(Error::Missing { what: "the DMEM mapper in the FWSEC application interface table", offset: data + IFACE }));

        // A command buffer that would lie outside the data.
        let mut r = good.clone();
        w32(&mut r, data + MAPPER + 8, DMEM_LEN as u32 - 8);
        assert!(matches!(fwsec(&r), Err(Error::Truncated { what: "the FWSEC command buffer", .. })));

        // A ROM with no FWSEC image at all.
        let mut r = image(2, 2, CODE_PCAT, false);
        r.extend(image(1, 1, CODE_EFI, true));
        assert_eq!(fwsec(&r), Err(Error::Missing { what: "an FWSEC image (code type 0xe0)", offset: 0 }));
    }

    #[test]
    fn describes_the_rom_in_plain_lines() {
        let lines = describe(&rom(3));
        assert_eq!(
            lines,
            [
                "VBIOS: 4096 bytes read, 4 image(s)",
                "image 0 at 0x0: PC-AT (x86), 1024 bytes, 10DE:2786",
                "image 1 at 0x400: EFI, 512 bytes, 10DE:2786",
                "image 2 at 0x600: FWSEC, 512 bytes, 10DE:2786",
                "image 3 at 0x800: FWSEC, 2048 bytes, 10DE:2786, last",
                "VBIOS version 95.04.00.12.34",
                "FWSEC found: descriptor version 3 at 0x880, code 256 bytes, data 752 bytes, 2 signature(s) of 384 bytes",
                "FWSEC: engine mask 0x0400, microcode id 2, signature versions 0x0005, command buffer 64 bytes",
            ]
        );
        assert_eq!(
            describe(&[0xFF; 64]),
            [
                "VBIOS: 64 bytes read, 0 image(s)",
                "the image chain stops: no ROM image at offset 0x0: it starts with 0xffff, not 0xaa55",
                "FWSEC not found: no ROM image at offset 0x0: it starts with 0xffff, not 0xaa55",
            ]
        );
    }

    /// Everything public, on bytes that may be anything.
    fn exercise(rom: &[u8]) {
        let _ = start(rom);
        let found = images(rom);
        for i in &found {
            let _ = (i.kind(), i.bytes(rom));
        }
        let _ = version(rom);
        assert!(!describe(rom).is_empty());
        if let Ok(f) = fwsec(rom) {
            let _ = (f.ucode(rom), f.fuse_register());
            for n in 0..4 {
                let _ = f.signature(rom, n);
            }
            let _ = f.patched(rom, Command::Sb);
            for fuse in [0, 1, 0b10, 0xFFFF_FFFF] {
                let _ = f.signature_index(fuse);
                let _ = f.load(rom, Command::Frts { addr: 0xFFE0_0000, size: 0x10_0000 }, fuse);
            }
        }
    }

    #[test]
    fn garbage_never_panics() {
        exercise(&[]);
        for len in [1, 2, 3, 4, 0x19, 0x1A, 0x200, 0x1000, 0x1_0000] {
            exercise(&vec![0xFFu8; len]);
            exercise(&vec![0u8; len]);
            exercise(&vec![0x55u8; len]);
        }
        assert!(images(&[0xFF; 4096]).is_empty() && images(&[0; 4096]).is_empty() && images(&[]).is_empty());
        assert!(fwsec(&[0xFF; 4096]).is_err() && fwsec(&[0; 4096]).is_err() && fwsec(&[]).is_err());

        // An IFR signature and nothing sensible behind it.
        let mut ifr = vec![0xFFu8; 0x2000];
        ifr[0..4].copy_from_slice(b"NVGI");
        for version in 0..=4u32 {
            w32(&mut ifr, 4, version << 8 | 0x7FFF << 16);
            exercise(&ifr);
        }

        // A good ROM cut short at every length.
        for version in [2, 3] {
            let good = rom(version);
            for len in 0..good.len() {
                exercise(&good[..len]);
            }
            // Cut inside the microcode, FWSEC cannot be found; cut in the padding after it, it can.
            assert!(matches!(fwsec(&good[..FW_B + 0x400]), Err(Error::Truncated { .. })));
            assert!(fwsec(&good[..good.len() - 0x40]).is_ok());
        }
    }

    #[test]
    fn damaged_roms_never_panic() {
        // A good ROM with a few bytes changed, many times over: sizes, counts and
        // pointers all get hit. The generator is fixed, so the test is repeatable.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for version in [2, 3] {
            let good = rom(version);
            // The places that steer the parser, so that damage lands where it matters.
            let hot = [0x18, 0x40, 0x50, 0x60, 0x68, BIT, BIT + 8, BIT + 12, 0x190, FW_A + TABLE_IN_A, FW_B + DESC_IN_B, FW_B + DESC_IN_B + 20, FW_B + DESC_IN_B + 32];
            for round in 0..20_000 {
                let mut r = good.clone();
                for _ in 0..1 + next() % 4 {
                    let at = if round % 2 == 0 {
                        hot[(next() % hot.len() as u64) as usize] + (next() % 8) as usize
                    } else {
                        (next() % r.len() as u64) as usize
                    };
                    r[at] = match next() % 4 {
                        0 => 0xFF,
                        1 => 0,
                        _ => next() as u8,
                    };
                }
                exercise(&r);
            }
        }
    }

    /// A real dump, when the owner has one: `VI0_VBIOS=path cargo test -p vi0_arch vbios -- --nocapture`.
    #[test]
    fn a_real_rom_if_one_is_given() {
        let Ok(path) = std::env::var("VI0_VBIOS") else { return };
        let rom = std::fs::read(&path).expect("VI0_VBIOS names a file that cannot be read");
        for line in describe(&rom) {
            std::println!("{line}");
        }
        exercise(&rom);
        let f = fwsec(&rom).expect("no FWSEC in the ROM given");
        assert!(images(&rom).iter().any(|i| i.code_type == CODE_FWSEC));
        assert_eq!(f.desc.version(), 3, "an Ada card has a version 3 descriptor");
        assert_eq!(f.fuse_register().map(|r| r & !0x3F), Some(0x82_41C0), "FWSEC runs on the GSP");
        // A fuse register of zero is version 0; whether the ROM signs it is the card's business.
        if let Ok(load) = f.load(&rom, Command::Frts { addr: 0x2_FFE0_0000, size: 0x10_0000 }, 0) {
            assert_eq!(load.bytes.len() % 256, 0);
        }
    }
}
