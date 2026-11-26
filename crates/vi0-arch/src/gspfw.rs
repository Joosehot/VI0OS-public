//! NVIDIA's firmware files for the card's processors: their layouts.
//!
//! An Ada chip (the RTX 4070 is AD104) runs NVIDIA's signed firmware, GSP-RM, on its
//! GSP processor. The host loads four files, which Linux asks for as
//! `nvidia/ad104/gsp/<name>-535.113.01.bin`:
//!
//! - `booter_load` and `booter_unload`: programs for the SEC2 processor, which put
//!   GSP-RM into protected memory and take it out again;
//! - `bootloader`: the first code the GSP processor runs in its RISC-V mode;
//! - `gsp`: GSP-RM itself, inside an ELF file.
//!
//! This module only reads the files and lays out the structures the host hands to
//! them. Nothing here touches the card. Every offset in a file is checked against the
//! file's length, so no input can make these functions panic.
//!
//! The layouts are facts taken from MIT-licensed sources: the Linux nouveau driver
//! (`drivers/gpu/drm/nouveau`) and NVIDIA's open-gpu-kernel-modules at the tag
//! 535.113.01. Each item names the file its layout comes from.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use core::fmt;
use core::ops::Range;

/// What was missing or malformed in a file, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// `what` needs `len` bytes at `offset`, but the file (or the part of it that
    /// `what` must lie in) is `end` bytes long.
    OutOfRange { what: &'static str, offset: u64, len: u64, end: u64 },
    /// The file does not start with the number its kind starts with.
    BadMagic { what: &'static str, found: u32, expected: u32 },
    /// A field holds a value the format does not allow.
    Invalid { what: &'static str, value: u64, why: &'static str },
    /// The ELF file has no section of this name.
    MissingSection { name: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::OutOfRange { what, offset, len, end } => write!(
                f,
                "{what}: {len} bytes at offset {offset:#x} do not fit, there are only {end:#x} bytes"
            ),
            Error::BadMagic { what, found, expected } => {
                write!(f, "{what}: starts with {found:#010x}, expected {expected:#010x}")
            }
            Error::Invalid { what, value, why } => write!(f, "{what} is {value:#x}: {why}"),
            Error::MissingSection { name } => write!(f, "the ELF file has no section named {name}"),
        }
    }
}

/// The range `offset..offset + len`, if it lies inside the first `end` bytes.
fn span(what: &'static str, offset: u64, len: u64, end: usize) -> Result<Range<usize>, Error> {
    let fail = Error::OutOfRange { what, offset, len, end: end as u64 };
    match offset.checked_add(len) {
        Some(stop) if stop <= end as u64 => Ok(offset as usize..stop as usize),
        _ => Err(fail),
    }
}

fn bytes<const N: usize>(file: &[u8], what: &'static str, offset: u64) -> Result<[u8; N], Error> {
    let range = span(what, offset, N as u64, file.len())?;
    let fail = Error::OutOfRange { what, offset, len: N as u64, end: file.len() as u64 };
    file.get(range).and_then(|b| <[u8; N]>::try_from(b).ok()).ok_or(fail)
}

fn rd16(file: &[u8], what: &'static str, offset: u64) -> Result<u16, Error> {
    bytes(file, what, offset).map(u16::from_le_bytes)
}

fn rd32(file: &[u8], what: &'static str, offset: u64) -> Result<u32, Error> {
    bytes(file, what, offset).map(u32::from_le_bytes)
}

fn rd64(file: &[u8], what: &'static str, offset: u64) -> Result<u64, Error> {
    bytes(file, what, offset).map(u64::from_le_bytes)
}

/// The number every `.bin` firmware file of NVIDIA's starts with (its PCI vendor id).
pub const BIN_MAGIC: u32 = 0x0000_10DE;

/// The header at the start of a booter or bootloader file: `struct nvfw_bin_hdr`
/// (nouveau, `include/nvfw/fw.h`). Six little-endian 32-bit fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinHeader {
    pub magic: u32,
    pub version: u32,
    /// `bin_size` as the file states it. In the real files it is not the file's
    /// length (it is larger), so nothing is checked against it.
    pub size: u32,
    /// Where the second header starts (an HS header or a RISC-V descriptor).
    pub header_offset: u32,
    /// Where the image starts, and how long it is.
    pub data_offset: u32,
    pub data_size: u32,
}

impl BinHeader {
    /// The image as a range of the file. `bin_header` has checked that it fits.
    pub fn image(&self) -> Range<usize> {
        let start = self.data_offset as usize;
        start..start.saturating_add(self.data_size as usize)
    }
}

/// Reads the binary header and checks its magic and that the image lies in the file.
pub fn bin_header(file: &[u8]) -> Result<BinHeader, Error> {
    let magic = rd32(file, "the binary header's magic", 0)?;
    if magic != BIN_MAGIC {
        return Err(Error::BadMagic { what: "the binary header", found: magic, expected: BIN_MAGIC });
    }
    let h = BinHeader {
        magic,
        version: rd32(file, "the binary header's version", 4)?,
        size: rd32(file, "the binary header's size field", 8)?,
        header_offset: rd32(file, "the binary header's header_offset", 12)?,
        data_offset: rd32(file, "the binary header's data_offset", 16)?,
        data_size: rd32(file, "the binary header's data_size", 20)?,
    };
    span("the image (data_offset, data_size)", h.data_offset as u64, h.data_size as u64, file.len())?;
    Ok(h)
}

/// The HS ("heavy secure") header, version 2: `struct nvfw_hs_header_v2` (nouveau,
/// `include/nvfw/hs.h`). Nine 32-bit fields at the binary header's `header_offset`.
/// Every offset in it counts from the start of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsHeaderV2 {
    /// Where the production signatures start, and how many bytes all of them take.
    pub sig_prod_offset: u32,
    pub sig_prod_size: u32,
    /// File offset of a 32-bit value: where in the image the signature goes.
    pub patch_loc: u32,
    /// File offset of a 32-bit value: an offset added to `sig_prod_offset`.
    pub patch_sig: u32,
    /// Three 32-bit values: fuse version, engine id, ucode id.
    pub meta_data_offset: u32,
    pub meta_data_size: u32,
    /// File offset of a 32-bit value: the number of signatures.
    pub num_sig: u32,
    /// Where the load header is, and its size.
    pub header_offset: u32,
    pub header_size: u32,
}

/// One application in the load header: code and data, as offsets into the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsApp {
    pub offset: u32,
    pub size: u32,
    pub data_offset: u32,
    pub data_size: u32,
}

/// The load header, version 2: `struct nvfw_hs_load_header_v2` (nouveau,
/// `include/nvfw/hs.h`). Five 32-bit fields, then four per application. All offsets
/// count from the start of the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HsLoadHeaderV2 {
    pub os_code_offset: u32,
    pub os_code_size: u32,
    pub os_data_offset: u32,
    pub os_data_size: u32,
    pub apps: Vec<HsApp>,
}

/// What the host loads onto the SEC2 falcon and where, as nouveau's
/// `ga102_gsp_booter_ctor` (`nvkm/subdev/gsp/ga102.c`) derives it from the load header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FalconLoad {
    /// Code: `imem_size` bytes at `imem_image_offset` of the image go to the falcon's
    /// code memory at `imem_base`.
    pub imem_image_offset: u32,
    pub imem_base: u32,
    pub imem_size: u32,
    /// Data: likewise for the falcon's data memory.
    pub dmem_image_offset: u32,
    pub dmem_base: u32,
    pub dmem_size: u32,
    /// Where the signature lies inside the data section. The boot ROM is told this.
    pub signature_dmem_offset: u32,
    /// Where the falcon starts running.
    pub boot_addr: u32,
}

/// A booter file (`booter_load`, `booter_unload`), parsed. The ranges point into the
/// file; nothing is copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Booter {
    pub bin: BinHeader,
    pub hs: HsHeaderV2,
    pub load: HsLoadHeaderV2,
    /// The image the falcon is loaded from.
    pub image: Range<usize>,
    /// All production signatures, one after another, `signature_size` bytes each.
    pub signatures: Range<usize>,
    pub signature_count: u32,
    pub signature_size: u32,
    /// Where in the image the chosen signature must be written before loading.
    pub patch_offset: u32,
    /// The three values of the meta data, which the boot ROM is told.
    pub fuse_version: u32,
    pub engine_id: u32,
    pub ucode_id: u32,
}

/// Parses a booter file. Follows `ga102_gsp_booter_ctor` (nouveau,
/// `nvkm/subdev/gsp/ga102.c`): binary header, HS header v2, the three values the HS
/// header points at, the meta data and the load header.
pub fn booter(file: &[u8]) -> Result<Booter, Error> {
    let bin = bin_header(file)?;
    let at = |i: u64| bin.header_offset as u64 + 4 * i;
    let hs = HsHeaderV2 {
        sig_prod_offset: rd32(file, "the HS header's sig_prod_offset", at(0))?,
        sig_prod_size: rd32(file, "the HS header's sig_prod_size", at(1))?,
        patch_loc: rd32(file, "the HS header's patch_loc", at(2))?,
        patch_sig: rd32(file, "the HS header's patch_sig", at(3))?,
        meta_data_offset: rd32(file, "the HS header's meta_data_offset", at(4))?,
        meta_data_size: rd32(file, "the HS header's meta_data_size", at(5))?,
        num_sig: rd32(file, "the HS header's num_sig", at(6))?,
        header_offset: rd32(file, "the HS header's header_offset", at(7))?,
        header_size: rd32(file, "the HS header's header_size", at(8))?,
    };
    let patch_offset = rd32(file, "the patch location (the value patch_loc points at)", hs.patch_loc as u64)?;
    let signature_base = rd32(file, "the signature base (the value patch_sig points at)", hs.patch_sig as u64)?;
    let signature_count = rd32(file, "the signature count (the value num_sig points at)", hs.num_sig as u64)?;
    if signature_count == 0 {
        return Err(Error::Invalid { what: "the signature count", value: 0, why: "a booter needs at least one signature" });
    }
    if hs.sig_prod_size == 0 || hs.sig_prod_size % signature_count != 0 {
        return Err(Error::Invalid {
            what: "sig_prod_size",
            value: hs.sig_prod_size as u64,
            why: "it must be a whole number of signatures and not zero",
        });
    }
    let signature_size = hs.sig_prod_size / signature_count;
    let signatures = span(
        "the signatures",
        hs.sig_prod_offset as u64 + signature_base as u64,
        hs.sig_prod_size as u64,
        file.len(),
    )?;

    if hs.meta_data_size < 12 {
        return Err(Error::Invalid {
            what: "meta_data_size",
            value: hs.meta_data_size as u64,
            why: "the meta data is three 32-bit values",
        });
    }
    let meta = |i: u64| hs.meta_data_offset as u64 + 4 * i;
    let fuse_version = rd32(file, "the meta data's fuse version", meta(0))?;
    let engine_id = rd32(file, "the meta data's engine id", meta(1))?;
    let ucode_id = rd32(file, "the meta data's ucode id", meta(2))?;

    let lh = |i: u64| hs.header_offset as u64 + 4 * i;
    let os_code_offset = rd32(file, "the load header's os_code_offset", lh(0))?;
    let os_code_size = rd32(file, "the load header's os_code_size", lh(1))?;
    let os_data_offset = rd32(file, "the load header's os_data_offset", lh(2))?;
    let os_data_size = rd32(file, "the load header's os_data_size", lh(3))?;
    let num_apps = rd32(file, "the load header's num_apps", lh(4))?;
    if num_apps == 0 {
        return Err(Error::Invalid { what: "num_apps", value: 0, why: "the code to load is the first application" });
    }
    // Checked before the list is allocated, so a wild count cannot ask for memory.
    span("the application list", lh(5), num_apps as u64 * 16, file.len())?;
    let mut apps = Vec::with_capacity(num_apps as usize);
    for i in 0..num_apps as u64 {
        let a = |j: u64| lh(5) + 16 * i + 4 * j;
        apps.push(HsApp {
            offset: rd32(file, "an application's offset", a(0))?,
            size: rd32(file, "an application's size", a(1))?,
            data_offset: rd32(file, "an application's data_offset", a(2))?,
            data_size: rd32(file, "an application's data_size", a(3))?,
        });
    }

    // The parts the host loads must lie inside the image.
    let image_len = bin.data_size as usize;
    let Some(first) = apps.first().copied() else {
        return Err(Error::Invalid { what: "num_apps", value: 0, why: "the code to load is the first application" });
    };
    span("the first application's code, inside the image", first.offset as u64, first.size as u64, image_len)?;
    let data = span("the data section, inside the image", os_data_offset as u64, os_data_size as u64, image_len)?;
    let place = span("the signature's place, inside the image", patch_offset as u64, signature_size as u64, image_len)?;
    if place.start < data.start || place.end > data.end {
        return Err(Error::Invalid {
            what: "the patch location",
            value: patch_offset as u64,
            why: "the signature's place must lie inside the data section",
        });
    }

    Ok(Booter {
        image: bin.image(),
        bin,
        hs,
        load: HsLoadHeaderV2 { os_code_offset, os_code_size, os_data_offset, os_data_size, apps },
        signatures,
        signature_count,
        signature_size,
        patch_offset,
        fuse_version,
        engine_id,
        ucode_id,
    })
}

impl Booter {
    /// The range of signature number `index` in the file.
    pub fn signature(&self, index: usize) -> Option<Range<usize>> {
        if index >= self.signature_count as usize {
            return None;
        }
        let start = self.signatures.start.checked_add(index.checked_mul(self.signature_size as usize)?)?;
        let end = start.checked_add(self.signature_size as usize)?;
        (end <= self.signatures.end).then_some(start..end)
    }

    /// The register (an offset in BAR0) that holds the fuse version this file's
    /// signature is chosen by: `ga100_flcn_fw_signature` (nouveau,
    /// `nvkm/falcon/ga100.c`). The engine id picks the register block; bit 0 is SEC2.
    pub fn fuse_register(&self) -> Option<u32> {
        let base: u32 = if self.engine_id & 0x001 != 0 {
            0x82_4140
        } else if self.engine_id & 0x004 != 0 {
            0x82_4100
        } else if self.engine_id & 0x400 != 0 {
            0x82_41C0
        } else {
            return None;
        };
        base.checked_add(self.ucode_id.checked_sub(1)?.checked_mul(4)?)
    }

    /// Which signature to use, given what `fuse_register` reads on the card: the same
    /// rule as `ga100_flcn_fw_signature`. With no fuse blown it is the last one;
    /// otherwise each blown fuse moves the choice one signature towards the first.
    /// None when the card's fuses are newer than this file.
    pub fn signature_index(&self, fuse_register_value: u32) -> Option<usize> {
        let index = if fuse_register_value == 0 {
            self.signature_count.checked_sub(1)?
        } else {
            let highest = 32 - fuse_register_value.leading_zeros();
            self.fuse_version.checked_sub(highest)?
        };
        (index < self.signature_count).then_some(index as usize)
    }

    /// What goes where on the falcon. The numbers were checked when the file was parsed.
    pub fn falcon_load(&self) -> FalconLoad {
        let first = self.load.apps.first().copied().unwrap_or(HsApp { offset: 0, size: 0, data_offset: 0, data_size: 0 });
        FalconLoad {
            imem_image_offset: first.offset,
            imem_base: 0,
            imem_size: first.size,
            dmem_image_offset: self.load.os_data_offset,
            dmem_base: 0,
            dmem_size: self.load.os_data_size,
            signature_dmem_offset: self.patch_offset.saturating_sub(self.load.os_data_offset),
            boot_addr: first.offset,
        }
    }

    /// A copy of the image with signature `index` written at its place: what the host
    /// puts into memory the card can read. `file` must be the file that was parsed.
    pub fn patched_image(&self, file: &[u8], index: usize) -> Result<Vec<u8>, Error> {
        let out_of = |what, r: &Range<usize>| Error::OutOfRange {
            what,
            offset: r.start as u64,
            len: r.len() as u64,
            end: file.len() as u64,
        };
        let sig_range = self.signature(index).ok_or(Error::Invalid {
            what: "the signature index",
            value: index as u64,
            why: "the file has fewer signatures",
        })?;
        let signature = file.get(sig_range.clone()).ok_or(out_of("the signature", &sig_range))?;
        let mut image = file.get(self.image.clone()).ok_or(out_of("the image", &self.image))?.to_vec();
        let place = span("the signature's place, inside the image", self.patch_offset as u64, signature.len() as u64, image.len())?;
        if let Some(target) = image.get_mut(place) {
            target.copy_from_slice(signature);
        }
        Ok(image)
    }
}

/// The descriptor of a RISC-V image: `RM_RISCV_UCODE_DESC` (NVIDIA
/// open-gpu-kernel-modules 535.113.01, `src/nvidia/arch/nvalloc/common/inc/rmRiscvUcode.h`;
/// the same in nouveau's `nvkm/subdev/gsp/rm/r535/nvrm/gsp.h`). Twenty-one 32-bit
/// fields at the binary header's `header_offset`; offsets count from the image's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscvDesc {
    pub version: u32,
    pub bootloader_offset: u32,
    pub bootloader_size: u32,
    pub bootloader_param_offset: u32,
    pub bootloader_param_size: u32,
    pub riscv_elf_offset: u32,
    pub riscv_elf_size: u32,
    pub app_version: u32,
    pub manifest_offset: u32,
    pub manifest_size: u32,
    pub monitor_data_offset: u32,
    pub monitor_data_size: u32,
    pub monitor_code_offset: u32,
    pub monitor_code_size: u32,
    pub is_monitor_enabled: u32,
    pub swbrom_code_offset: u32,
    pub swbrom_code_size: u32,
    pub swbrom_data_offset: u32,
    pub swbrom_data_size: u32,
    pub fb_reserved_size: u32,
    pub signed_as_code: u32,
}

/// The bootloader file, parsed. The host copies `image` into memory the card can read
/// and passes the monitor's code, data and manifest offsets on in `WprMeta`
/// (`r535_gsp_rm_boot_ctor`, nouveau `nvkm/subdev/gsp/rm/r535/gsp.c`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bootloader {
    pub bin: BinHeader,
    pub desc: RiscvDesc,
    pub image: Range<usize>,
}

/// Parses the bootloader file: binary header, then the RISC-V descriptor.
pub fn bootloader(file: &[u8]) -> Result<Bootloader, Error> {
    let bin = bin_header(file)?;
    let mut fields = [0u32; 21];
    for (i, field) in fields.iter_mut().enumerate() {
        *field = rd32(file, "the RISC-V descriptor", bin.header_offset as u64 + 4 * i as u64)?;
    }
    let [version, bootloader_offset, bootloader_size, bootloader_param_offset, bootloader_param_size, riscv_elf_offset, riscv_elf_size, app_version, manifest_offset, manifest_size, monitor_data_offset, monitor_data_size, monitor_code_offset, monitor_code_size, is_monitor_enabled, swbrom_code_offset, swbrom_code_size, swbrom_data_offset, swbrom_data_size, fb_reserved_size, signed_as_code] =
        fields;
    let desc = RiscvDesc {
        version,
        bootloader_offset,
        bootloader_size,
        bootloader_param_offset,
        bootloader_param_size,
        riscv_elf_offset,
        riscv_elf_size,
        app_version,
        manifest_offset,
        manifest_size,
        monitor_data_offset,
        monitor_data_size,
        monitor_code_offset,
        monitor_code_size,
        is_monitor_enabled,
        swbrom_code_offset,
        swbrom_code_size,
        swbrom_data_offset,
        swbrom_data_size,
        fb_reserved_size,
        signed_as_code,
    };
    let len = bin.data_size as usize;
    span("the monitor's code, inside the image", monitor_code_offset as u64, monitor_code_size as u64, len)?;
    span("the monitor's data, inside the image", monitor_data_offset as u64, monitor_data_size as u64, len)?;
    span("the manifest, inside the image", manifest_offset as u64, manifest_size as u64, len)?;
    Ok(Bootloader { image: bin.image(), bin, desc })
}

/// The section of the GSP file that holds GSP-RM itself.
pub const IMAGE_SECTION: &str = ".fwimage";
/// The section that holds the signature for Ada chips (nouveau,
/// `nvkm/subdev/gsp/ad102.c`: `.sig_section`).
pub const SIGNATURE_SECTION_AD10X: &str = ".fwsignature_ad10x";
/// The section that holds the version as text.
pub const VERSION_SECTION: &str = ".fwversion";

/// One section of an ELF file: its name and where its bytes are in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    /// `sh_type`: 1 is plain data, 8 takes no room in the file.
    pub kind: u32,
    /// Empty for a section that takes no room in the file.
    pub range: Range<usize>,
}

/// The sections of an ELF64 little-endian file. The layout is the ELF standard's
/// (`Elf64_Ehdr`, `Elf64_Shdr`); nouveau reads the same fields in
/// `r535_gsp_elf_section` (`nvkm/subdev/gsp/rm/r535/gsp.c`).
pub fn elf_sections(file: &[u8]) -> Result<Vec<Section>, Error> {
    const ELF_MAGIC: u32 = 0x464C_457F;
    let magic = rd32(file, "the ELF header's magic", 0)?;
    if magic != ELF_MAGIC {
        return Err(Error::BadMagic { what: "the ELF header", found: magic, expected: ELF_MAGIC });
    }
    let [class, data] = bytes::<2>(file, "the ELF header's class and byte order", 4)?;
    if class != 2 {
        return Err(Error::Invalid { what: "the ELF class", value: class as u64, why: "only 64-bit files (class 2) are read" });
    }
    if data != 1 {
        return Err(Error::Invalid { what: "the ELF byte order", value: data as u64, why: "only little-endian files (1) are read" });
    }
    let shoff = rd64(file, "the ELF header's e_shoff", 0x28)?;
    let shentsize = rd16(file, "the ELF header's e_shentsize", 0x3A)? as u64;
    let shnum = rd16(file, "the ELF header's e_shnum", 0x3C)? as u64;
    let shstrndx = rd16(file, "the ELF header's e_shstrndx", 0x3E)? as u64;
    if shentsize < 64 {
        return Err(Error::Invalid { what: "e_shentsize", value: shentsize, why: "a 64-bit section header is 64 bytes" });
    }
    if shnum == 0 {
        return Err(Error::Invalid { what: "e_shnum", value: 0, why: "the file has no sections" });
    }
    if shstrndx >= shnum {
        return Err(Error::Invalid { what: "e_shstrndx", value: shstrndx, why: "the section holding the names is not in the table" });
    }
    span("the section header table", shoff, shnum * shentsize, file.len())?;

    // (name offset, type, range in the file) of each section.
    let mut raw = Vec::with_capacity(shnum as usize);
    for i in 0..shnum {
        let base = shoff.checked_add(i * shentsize).ok_or(Error::OutOfRange {
            what: "a section header",
            offset: shoff,
            len: shnum * shentsize,
            end: file.len() as u64,
        })?;
        let name = rd32(file, "a section header's sh_name", base)?;
        let kind = rd32(file, "a section header's sh_type", base.saturating_add(4))?;
        let offset = rd64(file, "a section header's sh_offset", base.saturating_add(0x18))?;
        let size = rd64(file, "a section header's sh_size", base.saturating_add(0x20))?;
        let range = if kind == 8 { 0..0 } else { span("a section's bytes", offset, size, file.len())? };
        raw.push((name, kind, range));
    }
    let names_range = raw.get(shstrndx as usize).map(|s| s.2.clone()).unwrap_or(0..0);
    let names = file.get(names_range).unwrap_or(&[]);
    let mut sections = Vec::with_capacity(raw.len());
    for (name, kind, range) in raw {
        let tail = names.get(name as usize..).ok_or(Error::Invalid {
            what: "a section's name offset",
            value: name as u64,
            why: "it points past the table of names",
        })?;
        let end = tail.iter().position(|b| *b == 0).ok_or(Error::Invalid {
            what: "a section's name offset",
            value: name as u64,
            why: "the name does not end inside the table of names",
        })?;
        let text = String::from_utf8_lossy(tail.get(..end).unwrap_or(&[])).into_owned();
        sections.push(Section { name: text, kind, range });
    }
    Ok(sections)
}

/// The GSP file, parsed: where GSP-RM and its signature are. Ranges into the file;
/// the image is 38 MB and is never copied here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gsp {
    /// `.fwimage`: what the radix-3 table maps and the booter copies into protected memory.
    pub image: Range<usize>,
    /// The signature for the chip. The host copies it into memory the card can read,
    /// its size rounded up to 256 bytes (`r535_gsp_oneinit`).
    pub signature: Range<usize>,
    /// The name of the section the signature came from.
    pub signature_section: String,
    /// The text in `.fwversion`, if the file has it.
    pub version: Option<String>,
    pub sections: Vec<Section>,
}

/// Parses the GSP file for an Ada chip: `.fwimage` and `.fwsignature_ad10x`.
pub fn gsp(file: &[u8]) -> Result<Gsp, Error> {
    gsp_for(file, SIGNATURE_SECTION_AD10X)
}

/// Parses the GSP file, taking the signature from the named section (each chip
/// family has its own).
pub fn gsp_for(file: &[u8], signature_section: &str) -> Result<Gsp, Error> {
    let sections = elf_sections(file)?;
    let find = |name: &str| {
        sections.iter().find(|s| s.name == name).map(|s| s.range.clone()).ok_or(Error::MissingSection { name: name.to_string() })
    };
    let image = find(IMAGE_SECTION)?;
    if image.is_empty() {
        return Err(Error::Invalid { what: "the size of .fwimage", value: 0, why: "the section is empty" });
    }
    let signature = find(signature_section)?;
    if signature.is_empty() {
        return Err(Error::Invalid { what: "the size of the signature section", value: 0, why: "the section is empty" });
    }
    let version = find(VERSION_SECTION).ok().and_then(|r| file.get(r)).and_then(|b| {
        let end = b.iter().position(|c| *c == 0).unwrap_or(b.len());
        core::str::from_utf8(b.get(..end)?).ok().map(|s| s.to_string())
    });
    Ok(Gsp { image, signature, signature_section: signature_section.to_string(), version, sections })
}

/// The page size of everything the GSP is given: 4 KiB (nouveau,
/// `include/nvkm/subdev/gsp.h`).
pub const GSP_PAGE: u64 = 4096;
/// Entries in one page of a radix-3 table: 64-bit addresses.
pub const RADIX3_ENTRIES: u64 = 512;

/// How many pages the radix-3 table over an image takes. Level 0 and level 1 are
/// always one page each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Radix3Size {
    /// Pages of the image itself (its length rounded up).
    pub image_pages: u64,
    /// Pages of level 2: one entry per image page.
    pub level2_pages: u64,
}

/// The size of the radix-3 table for an image of `image_len` bytes. One level-1 page
/// names at most 512 level-2 pages, so the image is at most 1 GiB
/// (`nvkm_gsp_radix3_sg`, nouveau `nvkm/subdev/gsp/rm/r535/gsp.c`;
/// `kgspCreateRadix3_IMPL`, open-gpu-kernel-modules `kernel_gsp.c`).
pub fn radix3_size(image_len: u64) -> Result<Radix3Size, Error> {
    if image_len == 0 {
        return Err(Error::Invalid { what: "the image length", value: 0, why: "there is nothing to map" });
    }
    let image_pages = image_len.div_ceil(GSP_PAGE);
    let level2_pages = image_pages.div_ceil(RADIX3_ENTRIES);
    if level2_pages > RADIX3_ENTRIES {
        return Err(Error::Invalid { what: "the image length", value: image_len, why: "a radix-3 table maps at most 1 GiB" });
    }
    Ok(Radix3Size { image_pages, level2_pages })
}

/// The entries of a radix-3 table. Each level is written into its pages as
/// little-endian 64-bit values, the rest of a page left zero (`radix3_page`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Radix3 {
    /// One entry: the address of the level-1 page. The address of the level-0 page
    /// itself is what `WprMeta::radix3_addr` holds.
    pub level0: Vec<u64>,
    /// The address of each level-2 page.
    pub level1: Vec<u64>,
    /// The address of each page of the image. Entry `i` lives in level-2 page
    /// `i / 512`, at slot `i % 512`.
    pub level2: Vec<u64>,
}

/// Builds the radix-3 table: the host has put the image into the pages at
/// `image_pages` (in order), and has one page at `level1_page` and the pages at
/// `level2_pages` for the table. All addresses are the ones the card sees, and must be
/// 4 KiB aligned.
pub fn radix3(level1_page: u64, level2_pages: &[u64], image_pages: &[u64]) -> Result<Radix3, Error> {
    let size = radix3_size((image_pages.len() as u64).saturating_mul(GSP_PAGE))?;
    if level2_pages.len() as u64 != size.level2_pages {
        return Err(Error::Invalid {
            what: "the number of level-2 pages given",
            value: level2_pages.len() as u64,
            why: "the image needs one level-2 page for every 512 of its pages",
        });
    }
    let unaligned = core::iter::once(&level1_page).chain(level2_pages).chain(image_pages).find(|a| **a % GSP_PAGE != 0);
    if let Some(address) = unaligned {
        return Err(Error::Invalid { what: "a page address", value: *address, why: "it is not a multiple of 4 KiB" });
    }
    Ok(Radix3 { level0: vec![level1_page], level1: level2_pages.to_vec(), level2: image_pages.to_vec() })
}

impl Radix3 {
    /// The entries that belong in level-2 page number `page`.
    pub fn level2_page(&self, page: usize) -> Option<&[u64]> {
        self.level2.chunks(RADIX3_ENTRIES as usize).nth(page)
    }
}

/// One 4 KiB page of a radix-3 table as bytes: the entries, then zeroes. None for
/// more than 512 entries.
pub fn radix3_page(entries: &[u64]) -> Option<Vec<u8>> {
    if entries.len() as u64 > RADIX3_ENTRIES {
        return None;
    }
    let mut page = vec![0u8; GSP_PAGE as usize];
    for (slot, entry) in page.chunks_exact_mut(8).zip(entries) {
        slot.copy_from_slice(&entry.to_le_bytes());
    }
    Some(page)
}

fn put32(buf: &mut [u8], offset: usize, value: u32) {
    if let Some(slot) = buf.get_mut(offset..offset + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn put64(buf: &mut [u8], offset: usize, value: u64) {
    if let Some(slot) = buf.get_mut(offset..offset + 8) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

pub const WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;
pub const WPR_META_REVISION: u64 = 1;
/// What the booter writes into `verified` once it accepts the image.
pub const WPR_META_VERIFIED: u64 = 0xA0A0_A0A0_A0A0_A0A0;

/// `GspFwWprMeta` for 535.113.01: the 256-byte structure the host fills and whose
/// address the booter is given in the SEC2 mailbox registers (open-gpu-kernel-modules
/// `src/nvidia/arch/nvalloc/common/inc/gsp/gsp_fw_wpr_meta.h`; filled as in nouveau's
/// `tu102_gsp_wpr_meta_init`, `nvkm/subdev/gsp/tu102.c`). The fields here are the ones
/// the host sets on a first boot; the rest of the structure stays zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WprMeta {
    /// The address of the radix-3 table's level-0 page, and the image's size.
    pub radix3_addr: u64,
    pub radix3_elf_size: u64,
    /// The bootloader image in system memory, and the monitor's offsets inside it.
    pub bootloader_addr: u64,
    pub bootloader_size: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    /// The signature in system memory.
    pub signature_addr: u64,
    pub signature_size: u64,
    /// The layout of the top of VRAM. All are offsets into VRAM.
    pub rsvd_start: u64,
    pub non_wpr_heap_offset: u64,
    pub non_wpr_heap_size: u64,
    pub wpr_start: u64,
    pub heap_offset: u64,
    pub heap_size: u64,
    pub fw_offset: u64,
    pub boot_bin_offset: u64,
    pub frts_offset: u64,
    pub frts_size: u64,
    pub wpr_end: u64,
    pub fb_size: u64,
    pub vga_workspace_offset: u64,
    pub vga_workspace_size: u64,
}

impl WprMeta {
    pub const SIZE: usize = 256;

    /// The structure as the card reads it, magic and revision included.
    pub fn to_bytes(&self) -> [u8; 256] {
        let mut b = [0u8; 256];
        let fields = [
            WPR_META_MAGIC,
            WPR_META_REVISION,
            self.radix3_addr,
            self.radix3_elf_size,
            self.bootloader_addr,
            self.bootloader_size,
            self.bootloader_code_offset,
            self.bootloader_data_offset,
            self.bootloader_manifest_offset,
            self.signature_addr,
            self.signature_size,
            self.rsvd_start,
            self.non_wpr_heap_offset,
            self.non_wpr_heap_size,
            self.wpr_start,
            self.heap_offset,
            self.heap_size,
            self.fw_offset,
            self.boot_bin_offset,
            self.frts_offset,
            self.frts_size,
            self.wpr_end,
            self.fb_size,
            self.vga_workspace_offset,
            self.vga_workspace_size,
        ];
        // Twenty-five 64-bit fields from offset 0. What follows (the boot count at
        // 0xC8, the partition fields, the padding, `verified` at 0xF8) starts as zero.
        for (i, value) in fields.iter().enumerate() {
            put64(&mut b, 8 * i, *value);
        }
        b
    }
}

/// `LibosMemoryRegionInitArgument`: one named memory region handed to the GSP's
/// operating system (open-gpu-kernel-modules 535.113.01,
/// `src/common/uproc/os/common/include/libos_init_args.h`). 32 bytes: three 64-bit
/// fields, two bytes, padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosRegion {
    pub id8: u64,
    pub pa: u64,
    pub size: u64,
    /// 1: contiguous, 2: a radix-3 table.
    pub kind: u8,
    /// 1: system memory, 2: VRAM.
    pub loc: u8,
}

pub const LIBOS_KIND_CONTIGUOUS: u8 = 1;
pub const LIBOS_LOC_SYSMEM: u8 = 1;

/// A region's name as its 64-bit tag: the characters packed from the top, at most
/// eight (`r535_gsp_libos_id8`, nouveau `nvkm/subdev/gsp/rm/r535/gsp.c`).
pub fn libos_id8(name: &str) -> u64 {
    name.bytes().take(8).fold(0, |id, c| id << 8 | c as u64)
}

impl LibosRegion {
    pub const SIZE: usize = 32;

    /// A contiguous region in system memory: the only kind the boot uses.
    pub fn sysmem(name: &str, pa: u64, size: u64) -> LibosRegion {
        LibosRegion { id8: libos_id8(name), pa, size, kind: LIBOS_KIND_CONTIGUOUS, loc: LIBOS_LOC_SYSMEM }
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        let mut b = [0u8; 32];
        put64(&mut b, 0, self.id8);
        put64(&mut b, 8, self.pa);
        put64(&mut b, 16, self.size);
        b[24] = self.kind;
        b[25] = self.loc;
        b
    }
}

/// The names of the four regions the boot passes, in order: three log buffers and
/// the arguments for GSP-RM (`r535_gsp_libos_init`). The address of the page holding
/// the four `LibosRegion`s is written to the GSP falcon's mailbox registers.
pub const LIBOS_REGIONS: [&str; 4] = ["LOGINIT", "LOGINTR", "LOGRM", "RMARGS"];

/// `GSP_ARGUMENTS_CACHED` for 535.113.01: the arguments in the RMARGS region
/// (open-gpu-kernel-modules `src/nvidia/inc/kernel/gpu/gsp/gsp_init_args.h`; filled as
/// in nouveau's `r535_gsp_set_rmargs`). 80 bytes: the message queue arguments at 0,
/// the suspend/resume arguments at 0x30, the rest zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmArgs {
    /// Where the shared memory of the two queues is, and how many page addresses its
    /// table holds.
    pub shared_mem_addr: u64,
    pub page_table_entries: u32,
    /// Offsets of the command queue and the status queue in the shared memory.
    pub cmd_queue_offset: u64,
    pub stat_queue_offset: u64,
    /// True when the card comes back from suspend.
    pub resume: bool,
}

impl RmArgs {
    pub const SIZE: usize = 0x50;

    pub fn to_bytes(&self) -> [u8; 0x50] {
        let mut b = [0u8; 0x50];
        // MESSAGE_QUEUE_INIT_ARGUMENTS: 0x30 bytes, the two lockless offsets left zero.
        put64(&mut b, 0x00, self.shared_mem_addr);
        put32(&mut b, 0x08, self.page_table_entries);
        put64(&mut b, 0x10, self.cmd_queue_offset);
        put64(&mut b, 0x18, self.stat_queue_offset);
        // GSP_SR_INIT_ARGUMENTS: oldLevel, flags, bInPMTransition.
        if self.resume {
            put32(&mut b, 0x30, 3);
            b[0x38] = 1;
        }
        b
    }
}

/// The shared memory of the two message queues, as nouveau lays it out
/// (`r535_gsp_shared_init`): a table of page addresses, then the command queue, then
/// the status queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedLayout {
    /// Entries in the table: one for every page of the whole block, the table's own
    /// pages included.
    pub page_table_entries: u32,
    pub page_table_bytes: u64,
    pub cmd_queue_offset: u64,
    pub stat_queue_offset: u64,
    pub queue_bytes: u64,
    pub total_bytes: u64,
}

/// The layout for two queues of `queue_bytes` each (nouveau uses 0x40000). None when
/// the size is not a whole number of pages or too large.
pub fn shared_layout(queue_bytes: u64) -> Option<SharedLayout> {
    if queue_bytes == 0 || queue_bytes % GSP_PAGE != 0 || queue_bytes > u32::MAX as u64 / 4 {
        return None;
    }
    let queue_pages = 2 * queue_bytes / GSP_PAGE;
    let entries = queue_pages + (queue_pages * 8).div_ceil(GSP_PAGE);
    let table = (entries * 8).div_ceil(GSP_PAGE) * GSP_PAGE;
    Some(SharedLayout {
        page_table_entries: u32::try_from(entries).ok()?,
        page_table_bytes: table,
        cmd_queue_offset: table,
        stat_queue_offset: table + queue_bytes,
        queue_bytes,
        total_bytes: table + 2 * queue_bytes,
    })
}

impl SharedLayout {
    /// The table at the start of the block, which is contiguous and starts at `base`:
    /// the address of each of its pages.
    pub fn page_table(&self, base: u64) -> Vec<u64> {
        (0..self.page_table_entries as u64).map(|i| base.wrapping_add(i * GSP_PAGE)).collect()
    }

    /// The header the host writes at the start of the command queue: `msgqTxHeader`
    /// (eight 32-bit fields), as `r535_gsp_shared_init` fills it. The read pointer
    /// (`msgqRxHeader`) follows at offset 32 and starts as zero. The status queue's
    /// header is written by GSP-RM.
    pub fn command_queue_header(&self) -> [u8; 32] {
        let size = self.queue_bytes as u32;
        let page = GSP_PAGE as u32;
        let fields = [
            0,                    // version
            size,                 // size
            page,                 // msgSize
            size.saturating_sub(page) / page, // msgCount
            0,                    // writePtr
            1,                    // flags: "swap RX"
            32,                   // rxHdrOff
            page,                 // entryOff
        ];
        let mut b = [0u8; 32];
        for (i, value) in fields.iter().enumerate() {
            put32(&mut b, 4 * i, *value);
        }
        b
    }
}

/// A few plain lines about a firmware file, for a boot report: what it is, its
/// version if it says, sizes, signature count. A file that cannot be read gives one
/// line saying why.
pub fn describe(name: &str, file: &[u8]) -> Vec<String> {
    let short = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let mut lines = Vec::new();
    if file.get(..4) == Some(&[0x7F, b'E', b'L', b'F']) {
        match gsp(file) {
            Ok(g) => {
                lines.push(format!("{short}: GSP-RM image, an ELF file of {} bytes", file.len()));
                lines.push(match &g.version {
                    Some(v) => format!("version {v}"),
                    None => "the file does not say its version".to_string(),
                });
                lines.push(format!(
                    "{IMAGE_SECTION}: {} bytes at offset {:#x} ({} pages of 4 KiB)",
                    g.image.len(),
                    g.image.start,
                    (g.image.len() as u64).div_ceil(GSP_PAGE)
                ));
                lines.push(format!("{}: {} bytes at offset {:#x}", g.signature_section, g.signature.len(), g.signature.start));
                let all: Vec<&str> = g.sections.iter().map(|s| s.name.as_str()).filter(|n| n.starts_with(".fwsignature_")).collect();
                lines.push(format!("signature sections: {} ({})", all.len(), all.join(", ")));
            }
            Err(e) => lines.push(format!("{short}: not a GSP-RM image this driver can use: {e}")),
        }
    } else if short.starts_with("bootloader") {
        match bootloader(file) {
            Ok(b) => {
                lines.push(format!("{short}: bootloader for the GSP processor (RISC-V), {} bytes", file.len()));
                lines.push(format!(
                    "format version {}, descriptor version {}, application version {:#x}",
                    b.bin.version, b.desc.version, b.desc.app_version
                ));
                lines.push(format!("image: {} bytes at offset {:#x}", b.image.len(), b.image.start));
                lines.push(format!(
                    "monitor code {:#x} bytes at {:#x}, data {:#x} bytes at {:#x}, manifest {:#x} bytes at {:#x}",
                    b.desc.monitor_code_size,
                    b.desc.monitor_code_offset,
                    b.desc.monitor_data_size,
                    b.desc.monitor_data_offset,
                    b.desc.manifest_size,
                    b.desc.manifest_offset
                ));
                lines.push("signatures: none listed in this file".to_string());
            }
            Err(e) => lines.push(format!("{short}: not a bootloader this driver can use: {e}")),
        }
    } else {
        match booter(file) {
            Ok(b) => {
                let load = b.falcon_load();
                lines.push(format!("{short}: booter for the SEC2 processor, {} bytes", file.len()));
                lines.push(format!("format version {}, HS header version 2", b.bin.version));
                lines.push(format!(
                    "image: {} bytes at offset {:#x}; code {:#x} bytes at {:#x}, data {:#x} bytes at {:#x}",
                    b.image.len(),
                    b.image.start,
                    load.imem_size,
                    load.imem_image_offset,
                    load.dmem_size,
                    load.dmem_image_offset
                ));
                lines.push(format!(
                    "signatures: {} of {} bytes each; the chosen one goes to image offset {:#x}",
                    b.signature_count, b.signature_size, b.patch_offset
                ));
                lines.push(format!("fuse version {}, engine id {:#x}, ucode id {}", b.fuse_version, b.engine_id, b.ucode_id));
            }
            Err(e) => lines.push(format!("{short}: not a booter this driver can use: {e}")),
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le32(v: &mut Vec<u8>, values: &[u32]) {
        for x in values {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn poke32(v: &mut [u8], offset: usize, value: u32) {
        v[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// A booter file built by hand: three signatures of 8 bytes, two applications, a
    /// 96-byte image whose data section starts at 48 and takes the signature at 56.
    ///
    /// | bytes | what |
    /// |---|---|
    /// | 0..24 | binary header |
    /// | 24..60 | HS header |
    /// | 60..84 | signatures (sig_prod_offset 56 + the value 4 at patch_sig) |
    /// | 84, 88 | the values patch_loc and patch_sig point at |
    /// | 92..104 | meta data |
    /// | 104 | the signature count |
    /// | 108..160 | load header with two applications |
    /// | 160..256 | the image |
    fn booter_file() -> Vec<u8> {
        let mut v = Vec::new();
        le32(&mut v, &[0x10DE, 1, 0x200, 24, 160, 96]);
        le32(&mut v, &[56, 24, 84, 88, 92, 12, 104, 108, 52]);
        for s in 0..3u8 {
            v.extend_from_slice(&[0xA0 + s; 8]);
        }
        le32(&mut v, &[56, 4]);
        le32(&mut v, &[2, 1, 3]);
        le32(&mut v, &[3]);
        le32(&mut v, &[0, 16, 48, 48, 2]);
        le32(&mut v, &[16, 32, 16, 0]);
        le32(&mut v, &[1, 2, 3, 4]);
        assert_eq!(v.len(), 160);
        v.extend((0..96u8).map(|i| i | 0x80));
        v
    }

    #[test]
    fn reads_a_booter_field_by_field() {
        let file = booter_file();
        let b = booter(&file).unwrap();
        assert_eq!(b.bin, BinHeader { magic: 0x10DE, version: 1, size: 0x200, header_offset: 24, data_offset: 160, data_size: 96 });
        assert_eq!(
            b.hs,
            HsHeaderV2 {
                sig_prod_offset: 56,
                sig_prod_size: 24,
                patch_loc: 84,
                patch_sig: 88,
                meta_data_offset: 92,
                meta_data_size: 12,
                num_sig: 104,
                header_offset: 108,
                header_size: 52,
            }
        );
        assert_eq!(
            (b.load.os_code_offset, b.load.os_code_size, b.load.os_data_offset, b.load.os_data_size),
            (0, 16, 48, 48)
        );
        assert_eq!(
            b.load.apps,
            vec![
                HsApp { offset: 16, size: 32, data_offset: 16, data_size: 0 },
                HsApp { offset: 1, size: 2, data_offset: 3, data_size: 4 },
            ]
        );
        assert_eq!((b.image.clone(), b.signatures.clone()), (160..256, 60..84));
        assert_eq!((b.signature_count, b.signature_size, b.patch_offset), (3, 8, 56));
        assert_eq!((b.fuse_version, b.engine_id, b.ucode_id), (2, 1, 3));
        assert_eq!((b.signature(0), b.signature(2), b.signature(3)), (Some(60..68), Some(76..84), None));
        assert_eq!(
            b.falcon_load(),
            FalconLoad {
                imem_image_offset: 16,
                imem_base: 0,
                imem_size: 32,
                dmem_image_offset: 48,
                dmem_base: 0,
                dmem_size: 48,
                signature_dmem_offset: 8,
                boot_addr: 16,
            }
        );
    }

    #[test]
    fn chooses_and_patches_a_signature() {
        let file = booter_file();
        let b = booter(&file).unwrap();
        // SEC2 (engine id bit 0), ucode 3: the third register of the block.
        assert_eq!(b.fuse_register(), Some(0x82_4148));
        // No fuse blown: the last signature. Fuse version 2 in the file: one blown fuse
        // gives index 1, two give index 0, three are newer than the file.
        assert_eq!(b.signature_index(0), Some(2));
        assert_eq!(b.signature_index(0b1), Some(1));
        assert_eq!(b.signature_index(0b10), Some(0));
        assert_eq!(b.signature_index(0b11), Some(0));
        assert_eq!(b.signature_index(0b100), None);

        let image = b.patched_image(&file, 1).unwrap();
        assert_eq!(image.len(), 96);
        assert_eq!(&image[56..64], &[0xA1; 8]);
        // Everything else is the file's image, untouched.
        assert_eq!(&image[..56], &file[160..216]);
        assert_eq!(&image[64..], &file[224..]);
        assert!(b.patched_image(&file, 3).is_err());
        // The wrong (shorter) file is refused, not read out of bounds.
        assert!(b.patched_image(&file[..100], 0).is_err());

        let mut other = b.clone();
        other.engine_id = 0x400;
        other.ucode_id = 1;
        assert_eq!(other.fuse_register(), Some(0x82_41C0));
        other.engine_id = 4;
        assert_eq!(other.fuse_register(), Some(0x82_4100));
        other.engine_id = 2;
        assert_eq!(other.fuse_register(), None);
        other.engine_id = 1;
        other.ucode_id = 0;
        assert_eq!(other.fuse_register(), None);
    }

    #[test]
    fn says_what_is_wrong_with_a_booter() {
        let good = booter_file();
        let broken = |offset: usize, value: u32| {
            let mut f = good.clone();
            poke32(&mut f, offset, value);
            booter(&f).unwrap_err()
        };
        assert_eq!(broken(0, 0x1234), Error::BadMagic { what: "the binary header", found: 0x1234, expected: 0x10DE });
        // The image one byte longer than the file.
        assert!(matches!(broken(20, 97), Error::OutOfRange { what: "the image (data_offset, data_size)", offset: 160, len: 97, end: 256 }));
        // No signatures; a size that is not a whole number of them.
        assert!(matches!(broken(104, 0), Error::Invalid { what: "the signature count", .. }));
        assert!(matches!(broken(28, 25), Error::Invalid { what: "sig_prod_size", value: 25, .. }));
        // The signatures pushed past the end of the file.
        assert!(matches!(broken(88, 0xFFFF_FFFF), Error::OutOfRange { what: "the signatures", .. }));
        assert!(matches!(broken(44, 8), Error::Invalid { what: "meta_data_size", value: 8, .. }));
        assert!(matches!(broken(124, 0), Error::Invalid { what: "num_apps", .. }));
        // More applications than the file has room for: refused before anything is allocated.
        assert!(matches!(broken(124, 0xFFFF_FFFF), Error::OutOfRange { what: "the application list", .. }));
        // The first application's code, the data section and the signature's place must be in the image.
        assert!(matches!(broken(132, 81), Error::OutOfRange { what: "the first application's code, inside the image", end: 96, .. }));
        assert!(matches!(broken(120, 49), Error::OutOfRange { what: "the data section, inside the image", .. }));
        assert!(matches!(broken(84, 89), Error::OutOfRange { what: "the signature's place, inside the image", .. }));
        assert!(matches!(broken(84, 40), Error::Invalid { what: "the patch location", value: 40, .. }));
        // A header offset that points nowhere.
        assert!(matches!(broken(12, 0xFFFF_FFF0), Error::OutOfRange { .. }));

        let text = broken(20, 97).to_string();
        assert_eq!(text, "the image (data_offset, data_size): 97 bytes at offset 0xa0 do not fit, there are only 0x100 bytes");
        assert_eq!(broken(0, 0x1234).to_string(), "the binary header: starts with 0x00001234, expected 0x000010de");
        assert_eq!(broken(104, 0).to_string(), "the signature count is 0x0: a booter needs at least one signature");
    }

    /// A bootloader file built by hand: binary header, the 21-field descriptor at 24,
    /// a 64-byte image at 108.
    fn bootloader_file() -> Vec<u8> {
        let mut v = Vec::new();
        le32(&mut v, &[0x10DE, 1, 0x100, 24, 108, 64]);
        le32(&mut v, &[5, 56, 4, 60, 4, 101, 102, 0x1234, 0, 8, 8, 16, 24, 32, 1, 201, 202, 203, 204, 64, 0]);
        assert_eq!(v.len(), 108);
        v.extend(0..64u8);
        v
    }

    #[test]
    fn reads_a_bootloader_field_by_field() {
        let file = bootloader_file();
        let b = bootloader(&file).unwrap();
        assert_eq!(b.bin, BinHeader { magic: 0x10DE, version: 1, size: 0x100, header_offset: 24, data_offset: 108, data_size: 64 });
        assert_eq!(b.image, 108..172);
        assert_eq!(
            b.desc,
            RiscvDesc {
                version: 5,
                bootloader_offset: 56,
                bootloader_size: 4,
                bootloader_param_offset: 60,
                bootloader_param_size: 4,
                riscv_elf_offset: 101,
                riscv_elf_size: 102,
                app_version: 0x1234,
                manifest_offset: 0,
                manifest_size: 8,
                monitor_data_offset: 8,
                monitor_data_size: 16,
                monitor_code_offset: 24,
                monitor_code_size: 32,
                is_monitor_enabled: 1,
                swbrom_code_offset: 201,
                swbrom_code_size: 202,
                swbrom_data_offset: 203,
                swbrom_data_size: 204,
                fb_reserved_size: 64,
                signed_as_code: 0,
            }
        );
        // The monitor's parts must lie in the image.
        let broken = |offset: usize, value: u32| {
            let mut f = file.clone();
            poke32(&mut f, offset, value);
            bootloader(&f).unwrap_err()
        };
        assert!(matches!(broken(24 + 4 * 13, 41), Error::OutOfRange { what: "the monitor's code, inside the image", .. }));
        assert!(matches!(broken(24 + 4 * 10, 60), Error::OutOfRange { what: "the monitor's data, inside the image", .. }));
        assert!(matches!(broken(24 + 4 * 9, 65), Error::OutOfRange { what: "the manifest, inside the image", .. }));
        assert!(matches!(broken(12, 100), Error::OutOfRange { what: "the RISC-V descriptor", .. }));
    }

    /// An ELF64 file built by hand: header, the sections' bytes, then the section
    /// header table. Returns the file and where each section's bytes are.
    fn elf_file(sections: &[(&str, u32, &[u8])]) -> (Vec<u8>, Vec<Range<usize>>) {
        let mut names = vec![0u8];
        let mut name_offsets = vec![0u32];
        for (name, _, _) in sections {
            name_offsets.push(names.len() as u32);
            names.extend_from_slice(name.as_bytes());
            names.push(0);
        }
        let shstrtab = names.len() as u32;
        names.extend_from_slice(b".shstrtab\0");

        let mut v = vec![0u8; 64];
        let mut ranges = Vec::new();
        for (_, _, body) in sections {
            ranges.push(v.len()..v.len() + body.len());
            v.extend_from_slice(body);
        }
        let names_at = v.len();
        v.extend_from_slice(&names);
        let shoff = v.len();
        let header = |name: u32, kind: u32, offset: usize, size: usize| {
            let mut h = Vec::new();
            le32(&mut h, &[name, kind]);
            for x in [0u64, 0, offset as u64, size as u64, 0, 1, 0] {
                h.extend_from_slice(&x.to_le_bytes());
            }
            h.truncate(64);
            h.resize(64, 0);
            h
        };
        v.extend(header(0, 0, 0, 0));
        for (i, (_, kind, body)) in sections.iter().enumerate() {
            v.extend(header(name_offsets[i + 1], *kind, ranges[i].start, body.len()));
        }
        v.extend(header(shstrtab, 3, names_at, names.len()));
        let count = sections.len() as u16 + 2;
        v[..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        v[4] = 2;
        v[5] = 1;
        v[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        v[0x3A..0x3C].copy_from_slice(&64u16.to_le_bytes());
        v[0x3C..0x3E].copy_from_slice(&count.to_le_bytes());
        v[0x3E..0x40].copy_from_slice(&(count - 1).to_le_bytes());
        (v, ranges)
    }

    fn gsp_file() -> (Vec<u8>, Vec<Range<usize>>) {
        let image: Vec<u8> = (0..5000u32).map(|i| i as u8).collect();
        elf_file(&[
            (".fwimage", 1, &image),
            (".fwversion", 1, b"535.113.01\0"),
            (".fwsignature_ga10x", 1, &[0x11; 16]),
            (".fwsignature_ad10x", 1, &[0x22; 24]),
            (".bss", 8, &[]),
        ])
    }

    #[test]
    fn finds_the_image_and_the_signature_in_an_elf_file() {
        let (file, ranges) = gsp_file();
        let g = gsp(&file).unwrap();
        assert_eq!(g.image, ranges[0]);
        assert_eq!(g.image.len(), 5000);
        assert_eq!(g.signature, ranges[3]);
        assert_eq!(&file[g.signature.clone()], &[0x22; 24]);
        assert_eq!(g.signature_section, ".fwsignature_ad10x");
        assert_eq!(g.version.as_deref(), Some("535.113.01"));
        let names: Vec<&str> = g.sections.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["", ".fwimage", ".fwversion", ".fwsignature_ga10x", ".fwsignature_ad10x", ".bss", ".shstrtab"]);
        assert_eq!((g.sections[1].kind, g.sections[5].kind, g.sections[5].range.clone()), (1, 8, 0..0));
        // Another chip family's signature from the same file.
        assert_eq!(gsp_for(&file, ".fwsignature_ga10x").unwrap().signature, ranges[2]);
    }

    #[test]
    fn says_what_is_wrong_with_an_elf_file() {
        let (good, _) = gsp_file();
        assert_eq!(
            gsp_for(&good, ".fwsignature_tu10x").unwrap_err().to_string(),
            "the ELF file has no section named .fwsignature_tu10x"
        );
        let (no_image, _) = elf_file(&[(".fwsignature_ad10x", 1, &[1; 8])]);
        assert_eq!(gsp(&no_image).unwrap_err(), Error::MissingSection { name: ".fwimage".to_string() });
        let (empty_image, _) = elf_file(&[(".fwimage", 1, &[]), (".fwsignature_ad10x", 1, &[1; 8])]);
        assert!(matches!(gsp(&empty_image).unwrap_err(), Error::Invalid { what: "the size of .fwimage", .. }));
        let (no_version, _) = elf_file(&[(".fwimage", 1, &[7; 8]), (".fwsignature_ad10x", 1, &[1; 8])]);
        assert_eq!(gsp(&no_version).unwrap().version, None);

        let broken = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut f = good.clone();
            change(&mut f);
            gsp(&f).unwrap_err()
        };
        assert!(matches!(broken(&|f| f[0] = 0), Error::BadMagic { what: "the ELF header", .. }));
        assert!(matches!(broken(&|f| f[4] = 1), Error::Invalid { what: "the ELF class", value: 1, .. }));
        assert!(matches!(broken(&|f| f[5] = 2), Error::Invalid { what: "the ELF byte order", value: 2, .. }));
        assert!(matches!(broken(&|f| f[0x3A] = 63), Error::Invalid { what: "e_shentsize", value: 63, .. }));
        assert!(matches!(broken(&|f| f[0x3C] = 0), Error::Invalid { what: "e_shnum", .. }));
        assert!(matches!(broken(&|f| f[0x3E] = 7), Error::Invalid { what: "e_shstrndx", value: 7, .. }));
        assert!(matches!(broken(&|f| f[0x3C] = 8), Error::OutOfRange { what: "the section header table", .. }));
        assert!(matches!(broken(&|f| f[0x2F] = 0xFF), Error::OutOfRange { what: "the section header table", .. }));
        // The first real section's size and name offset, in its header (the second of the table).
        let shoff = u64::from_le_bytes(good[0x28..0x30].try_into().unwrap()) as usize;
        let first = shoff + 64;
        assert!(matches!(broken(&|f| f[first + 0x27] = 0x7F), Error::OutOfRange { what: "a section's bytes", .. }));
        assert!(matches!(broken(&|f| poke32(f, first, 5000)), Error::Invalid { what: "a section's name offset", value: 5000, .. }));
        // A table of names with no zero byte at its end: the last name does not end.
        let names_header = shoff + 64 * 6;
        let size = u64::from_le_bytes(good[names_header + 0x20..names_header + 0x28].try_into().unwrap());
        let cut = |f: &mut Vec<u8>| f[names_header + 0x20..names_header + 0x28].copy_from_slice(&(size - 1).to_le_bytes());
        assert!(matches!(broken(&cut), Error::Invalid { what: "a section's name offset", why: "the name does not end inside the table of names", .. }));
    }

    #[test]
    fn builds_the_radix3_table() {
        // The real image: 0x2448000 bytes is 9288 pages, whose entries fill 18 level-2
        // pages and 72 slots of a 19th.
        assert_eq!(radix3_size(0x244_8000).unwrap(), Radix3Size { image_pages: 9288, level2_pages: 19 });
        assert_eq!(radix3_size(1).unwrap(), Radix3Size { image_pages: 1, level2_pages: 1 });
        assert_eq!(radix3_size(4096 * 512).unwrap(), Radix3Size { image_pages: 512, level2_pages: 1 });
        assert_eq!(radix3_size(4096 * 512 + 1).unwrap(), Radix3Size { image_pages: 513, level2_pages: 2 });
        assert_eq!(radix3_size(1 << 30).unwrap(), Radix3Size { image_pages: 512 * 512, level2_pages: 512 });
        assert!(matches!(radix3_size((1 << 30) + 1), Err(Error::Invalid { what: "the image length", .. })));
        assert!(matches!(radix3_size(0), Err(Error::Invalid { what: "the image length", value: 0, .. })));
        assert!(radix3_size(u64::MAX).is_err());

        // 1000 image pages scattered through memory, two level-2 pages.
        let image: Vec<u64> = (0..1000u64).map(|i| 0x1_0000_0000 + (i * 7 % 1000) * 0x1000).collect();
        let t = radix3(0x5000, &[0x9000, 0x3000], &image).unwrap();
        assert_eq!(t.level0, [0x5000]);
        assert_eq!(t.level1, [0x9000, 0x3000]);
        assert_eq!(t.level2, image);
        assert_eq!(t.level2_page(0).unwrap(), &image[..512]);
        assert_eq!(t.level2_page(1).unwrap(), &image[512..]);
        assert_eq!(t.level2_page(2), None);

        let page = radix3_page(t.level2_page(1).unwrap()).unwrap();
        assert_eq!(page.len(), 4096);
        assert_eq!(&page[..8], &image[512].to_le_bytes());
        assert_eq!(&page[8 * 487..8 * 488], &image[999].to_le_bytes());
        assert!(page[8 * 488..].iter().all(|b| *b == 0));
        assert_eq!(radix3_page(&[0x1122_3344_5566_7000])
            .unwrap()[..9], [0x00, 0x70, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0]);
        assert_eq!(radix3_page(&[0; 513]), None);

        // The wrong number of level-2 pages, no image, an address off the page grid.
        assert!(matches!(radix3(0x5000, &[0x9000], &image), Err(Error::Invalid { what: "the number of level-2 pages given", value: 1, .. })));
        assert!(matches!(radix3(0x5000, &[], &[]), Err(Error::Invalid { what: "the image length", .. })));
        assert!(matches!(radix3(0x5001, &[0x9000], &[0x1000]), Err(Error::Invalid { what: "a page address", value: 0x5001, .. })));
        assert!(matches!(radix3(0x5000, &[0x9800], &[0x1000]), Err(Error::Invalid { what: "a page address", value: 0x9800, .. })));
        assert!(matches!(radix3(0x5000, &[0x9000], &[0x1000, 0x2FFF]), Err(Error::Invalid { what: "a page address", value: 0x2FFF, .. })));
    }

    #[test]
    fn lays_out_the_structures_the_host_fills() {
        // GspFwWprMeta: every field given its own number, then found at its offset.
        let m = WprMeta {
            radix3_addr: 1,
            radix3_elf_size: 2,
            bootloader_addr: 3,
            bootloader_size: 4,
            bootloader_code_offset: 5,
            bootloader_data_offset: 6,
            bootloader_manifest_offset: 7,
            signature_addr: 8,
            signature_size: 9,
            rsvd_start: 10,
            non_wpr_heap_offset: 11,
            non_wpr_heap_size: 12,
            wpr_start: 13,
            heap_offset: 14,
            heap_size: 15,
            fw_offset: 16,
            boot_bin_offset: 17,
            frts_offset: 18,
            frts_size: 19,
            wpr_end: 20,
            fb_size: 21,
            vga_workspace_offset: 22,
            vga_workspace_size: 0x0123_4567_89AB_CDEF,
        };
        let b = m.to_bytes();
        let at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!((at(0), at(8)), (0xDC3A_AE21_371A_60B3, 1));
        assert_eq!((at(0x10), at(0x18), at(0x20), at(0x28)), (1, 2, 3, 4));
        assert_eq!((at(0x30), at(0x38), at(0x40)), (5, 6, 7));
        assert_eq!((at(0x48), at(0x50)), (8, 9));
        assert_eq!((at(0x58), at(0x60), at(0x68), at(0x70)), (10, 11, 12, 13));
        assert_eq!((at(0x78), at(0x80), at(0x88), at(0x90)), (14, 15, 16, 17));
        assert_eq!((at(0x98), at(0xA0), at(0xA8), at(0xB0)), (18, 19, 20, 21));
        assert_eq!((at(0xB8), at(0xC0)), (22, 0x0123_4567_89AB_CDEF));
        assert!(b[0xC8..].iter().all(|x| *x == 0));
        assert_eq!((b.len(), WprMeta::SIZE), (256, 256));

        // The libos regions: the name packed from the top, as the C code does it.
        assert_eq!(libos_id8("LOGINIT"), 0x004C_4F47_494E_4954);
        assert_eq!(libos_id8("RMARGS"), 0x0000_524D_4152_4753);
        assert_eq!(libos_id8("ABCDEFGHIJ"), 0x4142_4344_4546_4748);
        assert_eq!(libos_id8(""), 0);
        let r = LibosRegion::sysmem("LOGRM", 0x1234_5000, 0x10000).to_bytes();
        assert_eq!(&r[..8], &0x0000_004C_4F47_524Du64.to_le_bytes());
        assert_eq!(&r[8..16], &0x1234_5000u64.to_le_bytes());
        assert_eq!(&r[16..24], &0x10000u64.to_le_bytes());
        assert_eq!(&r[24..], &[1, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(LIBOS_REGIONS, ["LOGINIT", "LOGINTR", "LOGRM", "RMARGS"]);

        // The shared memory of the queues, with nouveau's sizes: 0x80 queue pages and
        // the one page of the table itself make 0x81 entries.
        let s = shared_layout(0x40000).unwrap();
        assert_eq!(
            s,
            SharedLayout {
                page_table_entries: 0x81,
                page_table_bytes: 0x1000,
                cmd_queue_offset: 0x1000,
                stat_queue_offset: 0x41000,
                queue_bytes: 0x40000,
                total_bytes: 0x81000,
            }
        );
        let table = s.page_table(0x7000_0000);
        assert_eq!((table.len(), table[0], table[1], table[0x80]), (0x81, 0x7000_0000, 0x7000_1000, 0x7008_0000));
        let h = s.command_queue_header();
        let field = |i: usize| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(
            [field(0), field(1), field(2), field(3), field(4), field(5), field(6), field(7)],
            [0, 0x40000, 0x1000, 0x3F, 0, 1, 32, 0x1000]
        );
        assert_eq!((shared_layout(0), shared_layout(0x40001), shared_layout(1 << 40)), (None, None, None));

        // The arguments for GSP-RM.
        let a = RmArgs {
            shared_mem_addr: 0x7000_0000,
            page_table_entries: s.page_table_entries,
            cmd_queue_offset: s.cmd_queue_offset,
            stat_queue_offset: s.stat_queue_offset,
            resume: false,
        };
        let b = a.to_bytes();
        let at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!((at(0), at(8), at(0x10), at(0x18)), (0x7000_0000, 0x81, 0x1000, 0x41000));
        assert!(b[0x20..].iter().all(|x| *x == 0));
        assert_eq!(b.len(), 0x50);
        let b = RmArgs { resume: true, ..a }.to_bytes();
        assert_eq!((&b[0x30..0x34], &b[0x34..0x38], b[0x38]), (&[3u8, 0, 0, 0][..], &[0u8; 4][..], 1));
        assert!(b[0x39..].iter().all(|x| *x == 0));
    }

    #[test]
    fn describes_each_kind_of_file() {
        assert_eq!(
            describe("nvidia/ad104/gsp/booter_load-535.113.01.bin", &booter_file()),
            [
                "booter_load-535.113.01.bin: booter for the SEC2 processor, 256 bytes",
                "format version 1, HS header version 2",
                "image: 96 bytes at offset 0xa0; code 0x20 bytes at 0x10, data 0x30 bytes at 0x30",
                "signatures: 3 of 8 bytes each; the chosen one goes to image offset 0x38",
                "fuse version 2, engine id 0x1, ucode id 3",
            ]
        );
        assert_eq!(
            describe("C:\\fw\\bootloader-535.113.01.bin", &bootloader_file()),
            [
                "bootloader-535.113.01.bin: bootloader for the GSP processor (RISC-V), 172 bytes",
                "format version 1, descriptor version 5, application version 0x1234",
                "image: 64 bytes at offset 0x6c",
                "monitor code 0x20 bytes at 0x18, data 0x10 bytes at 0x8, manifest 0x8 bytes at 0x0",
                "signatures: none listed in this file",
            ]
        );
        let (file, ranges) = gsp_file();
        assert_eq!(
            describe("gsp-535.113.01.bin", &file),
            [
                format!("gsp-535.113.01.bin: GSP-RM image, an ELF file of {} bytes", file.len()),
                "version 535.113.01".to_string(),
                ".fwimage: 5000 bytes at offset 0x40 (2 pages of 4 KiB)".to_string(),
                format!(".fwsignature_ad10x: 24 bytes at offset {:#x}", ranges[3].start),
                "signature sections: 2 (.fwsignature_ga10x, .fwsignature_ad10x)".to_string(),
            ]
        );
        assert_eq!(
            describe("x/booter_unload.bin", &[]),
            ["booter_unload.bin: not a booter this driver can use: the binary header's magic: 4 bytes at offset 0x0 do not fit, there are only 0x0 bytes"]
        );
        assert_eq!(describe("bootloader.bin", &[0xFF; 8]).len(), 1);
        assert_eq!(
            describe("gsp.bin", &[0x7F, b'E', b'L', b'F', 1, 1]),
            ["gsp.bin: not a GSP-RM image this driver can use: the ELF class is 0x1: only 64-bit files (class 2) are read"]
        );
    }

    /// Runs everything that takes a file. The point is that it returns.
    fn read_every_way(file: &[u8]) -> (bool, bool, bool) {
        let b = booter(file);
        if let Ok(b) = &b {
            let _ = b.falcon_load();
            let _ = b.fuse_register();
            for value in [0, 1, 0x8000_0000, u32::MAX] {
                if let Some(index) = b.signature_index(value) {
                    assert!(b.patched_image(file, index).is_ok());
                }
            }
            assert!(b.patched_image(file, b.signature_count as usize).is_err());
        }
        let l = bootloader(file);
        let g = gsp(file);
        let _ = elf_sections(file);
        for name in ["booter_load.bin", "bootloader.bin", "gsp.bin", ""] {
            assert!(!describe(name, file).is_empty());
        }
        (b.is_ok(), l.is_ok(), g.is_ok())
    }

    #[test]
    fn garbage_is_refused_and_never_panics() {
        assert_eq!(read_every_way(&[]), (false, false, false));
        for len in [1, 3, 4, 23, 24, 63, 64, 108, 256, 4096, 70000] {
            assert_eq!(read_every_way(&vec![0xFF; len]), (false, false, false), "0xFF x {len}");
            assert_eq!(read_every_way(&vec![0x00; len]), (false, false, false), "0x00 x {len}");
        }
        // Right magic, everything else all ones.
        let mut ones = vec![0xFF; 4096];
        ones[..4].copy_from_slice(&0x10DEu32.to_le_bytes());
        assert_eq!(read_every_way(&ones), (false, false, false));
        ones[..6].copy_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1]);
        assert_eq!(read_every_way(&ones), (false, false, false));

        // Every truncation of each hand-built file is refused by its own parser.
        let files = [booter_file(), bootloader_file(), gsp_file().0];
        for (kind, file) in files.iter().enumerate() {
            let whole = read_every_way(file);
            assert!([whole.0, whole.1, whole.2][kind]);
            for len in 0..file.len() {
                let cut = read_every_way(&file[..len]);
                assert!(![cut.0, cut.1, cut.2][kind], "kind {kind} cut to {len} bytes was accepted");
            }
        }

        // Each file with a few bytes or 32-bit fields overwritten by a fixed stream of
        // numbers: whatever comes out, it must come out as Ok or Err.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for file in &files {
            for _ in 0..3000 {
                let mut f = file.clone();
                for _ in 0..1 + next() % 4 {
                    let at = (next() % f.len() as u64) as usize;
                    let value = match next() % 4 {
                        0 => next() as u32,
                        1 => (next() % 512) as u32,
                        2 => 0xFFFF_FFFF,
                        _ => f.len() as u32 - (next() % 64) as u32,
                    };
                    if next() % 3 == 0 || at + 4 > f.len() {
                        f[at] = value as u8;
                    } else {
                        poke32(&mut f, at & !3, value);
                    }
                }
                read_every_way(&f);
            }
        }
    }

    /// The real files, when `VI0_FIRMWARE` names the folder they were downloaded to
    /// (`<folder>/nvidia/ad104/gsp/`). Skipped without it: the files are NVIDIA's and
    /// are not in the repository.
    #[test]
    fn reads_the_real_files() {
        let Ok(folder) = std::env::var("VI0_FIRMWARE") else { return };
        let read = |name: &str| {
            let path = std::path::Path::new(&folder).join("nvidia/ad104/gsp").join(name);
            std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        };

        for (name, len, image_len, code, data) in [
            ("booter_load-535.113.01.bin", 55928, 0xD700, 0x7600, (0x7700, 0x6000)),
            ("booter_unload-535.113.01.bin", 39800, 0x9800, 0x4800, (0x4900, 0x4E00)),
        ] {
            let file = read(name);
            assert_eq!(file.len(), len, "{name}");
            let b = booter(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!((b.bin.version, b.bin.header_offset, b.bin.data_offset, b.bin.data_size), (1, 0x18, 0x378, image_len));
            assert_eq!(b.image, 0x378..len);
            // Two RSA-3072 signatures of 384 bytes, right after the HS header.
            assert_eq!((b.signature_count, b.signature_size, b.signatures.clone()), (2, 384, 0x3C..0x33C));
            assert_eq!((b.fuse_version, b.engine_id, b.ucode_id), (1, 1, 3));
            assert_eq!(b.fuse_register(), Some(0x82_4148));
            assert_eq!((b.signature_index(0), b.signature_index(1), b.signature_index(2)), (Some(1), Some(0), None));
            assert_eq!(b.load.apps, [HsApp { offset: 0x100, size: code, data_offset: 0x100, data_size: 0 }]);
            assert_eq!((b.load.os_code_offset, b.load.os_code_size), (0, 0x100));
            assert_eq!((b.load.os_data_offset, b.load.os_data_size), data);
            // The signature goes 16 bytes into the data section, which is zero there in the file.
            let load = b.falcon_load();
            assert_eq!((b.patch_offset, load.signature_dmem_offset, load.boot_addr), (data.0 + 0x10, 0x10, 0x100));
            let place = 0x378 + b.patch_offset as usize;
            assert!(file[place..place + 384].iter().all(|x| *x == 0));
            let patched = b.patched_image(&file, 1).unwrap();
            assert_eq!(patched.len(), image_len as usize);
            assert_eq!(&patched[b.patch_offset as usize..][..384], &file[0x3C + 384..0x33C]);
            for line in describe(name, &file) {
                std::println!("{line}");
            }
        }

        let file = read("bootloader-535.113.01.bin");
        assert_eq!(file.len(), 32876);
        let b = bootloader(&file).unwrap();
        assert_eq!((b.bin.header_offset, b.image.clone()), (0x18, 0x6C..32876));
        let d = b.desc;
        assert_eq!((d.version, d.app_version, d.is_monitor_enabled, d.fb_reserved_size), (5, 0, 1, 0x8000));
        assert_eq!((d.manifest_offset, d.manifest_size), (0, 0x800));
        assert_eq!((d.monitor_data_offset, d.monitor_data_size), (0x800, 0x4000));
        assert_eq!((d.monitor_code_offset, d.monitor_code_size), (0x4800, 0x2500));
        assert_eq!((d.bootloader_offset, d.bootloader_size, d.bootloader_param_offset, d.bootloader_param_size), (0x7000, 0x458, 0x7458, 0x10));
        for line in describe("bootloader-535.113.01.bin", &file) {
            std::println!("{line}");
        }

        let file = read("gsp-535.113.01.bin");
        assert_eq!(file.len(), 38_061_600);
        let g = gsp(&file).unwrap();
        assert_eq!(g.version.as_deref(), Some("535.113.01"));
        assert_eq!(g.image, 0x40..0x244_8040);
        assert_eq!(g.signature, 0x244_A04B..0x244_B04B);
        assert_eq!(radix3_size(g.image.len() as u64).unwrap(), Radix3Size { image_pages: 9288, level2_pages: 19 });
        let names: Vec<&str> = g.sections.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "",
                ".fwimage",
                ".fwversion",
                ".fwsignature_cc_gh100",
                ".fwsignature_gh100",
                ".fwsignature_ad10x",
                ".fwsignature_ga10x",
                ".symtab",
                ".strtab",
                ".shstrtab",
            ]
        );
        // The four signatures are different, so taking the wrong section would matter.
        let ga = gsp_for(&file, ".fwsignature_ga10x").unwrap().signature;
        assert_eq!(ga.len(), 4096);
        assert_ne!(&file[g.signature.clone()], &file[ga]);
        for line in describe("gsp-535.113.01.bin", &file) {
            std::println!("{line}");
        }
    }
}
