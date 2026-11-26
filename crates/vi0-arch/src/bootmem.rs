//! Everything the host puts in memory before the GSP boot, in one contiguous piece
//! the card can read: what nouveau's r535_gsp_oneinit, r535_gsp_libos_init,
//! r535_gsp_rmargs_init, r535_gsp_shared_init, nvkm_gsp_radix3_sg and
//! tu102_gsp_wpr_meta_init prepare in separate allocations.

use core::fmt;
use crate::falcon::Dma;
use crate::gspfw::{self, LibosRegion, RmArgs, WprMeta, LIBOS_REGIONS};
use crate::wprlayout;
use alloc::vec;

/// The two firmware files, whole.
#[derive(Clone, Copy, Debug)]
pub struct Files<'a> {
    pub gsp: &'a [u8],
    pub bootloader: &'a [u8],
}

/// What stopped the placing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A firmware file ("gsp" or "bootloader") could not be read.
    Firmware { file: &'static str, error: gspfw::Error },
    /// The top of VRAM could not be laid out.
    Layout(wprlayout::Error),
    DmaTooSmall { needed: usize, len: usize },
    DmaUnaligned { phys: u64 },
    /// The shared block for queues of this size could not be laid out.
    SharedLayout { queue_bytes: u64 },
    /// A radix3 page (`level`, page index) could not be built from the table.
    Radix3 { level: &'static str, page: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Firmware { file, error } => write!(f, "boot memory: the {file} firmware file cannot be used: {error}"),
            Error::Layout(e) => write!(f, "boot memory: the top of VRAM cannot be laid out: {e}"),
            Error::DmaTooSmall { needed, len } => {
                write!(f, "boot memory: {needed:#x} bytes are needed and the card-readable memory has only {len:#x}")
            }
            Error::DmaUnaligned { phys } => {
                write!(f, "boot memory: the card-readable memory starts at {phys:#x}, which is not a multiple of 4 KiB")
            }
            Error::SharedLayout { queue_bytes } => {
                write!(f, "boot memory: the shared block for queues of {queue_bytes:#x} bytes cannot be laid out")
            }
            Error::Radix3 { level, page } => {
                write!(f, "boot memory: radix3 {level} page {page} cannot be built from the page table")
            }
        }
    }
}

/// Each log buffer's size (r535_gsp_libos_init).
pub const LOG_BYTES: usize = 0x10000;
/// Each message queue's size (r535_gsp_shared_init).
pub const QUEUE_BYTES: u64 = 0x40000;
pub const PAGE: usize = 4096;

/// Where each piece went: (offset in the piece, length in bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    pub wpr_meta: (usize, usize),
    pub libos: (usize, usize),
    pub rmargs: (usize, usize),
    pub loginit: (usize, usize),
    pub logintr: (usize, usize),
    pub logrm: (usize, usize),
    pub shared_offset: usize,
    pub shared: gspfw::SharedLayout,
    pub signature: (usize, usize),
    pub bootloader: (usize, usize),
    pub radix3_level0: (usize, usize),
    pub radix3_level1: (usize, usize),
    pub radix3_level2: (usize, usize),
    pub image: (usize, usize),
    /// What the booter is told in its mailboxes.
    pub wpr_meta_address: u64,
    /// What the GSP is told in its mailboxes.
    pub libos_address: u64,
    pub layout: wprlayout::Layout,
}

/// How many bytes `place` needs, every piece on whole 4 KiB pages.
pub fn needed(files: &Files) -> Result<usize, Error> {
    let up = |n: usize| n.div_ceil(PAGE) * PAGE;
    let g = gspfw::gsp(files.gsp).map_err(|error| Error::Firmware { file: "gsp", error })?;
    let b = gspfw::bootloader(files.bootloader).map_err(|error| Error::Firmware { file: "bootloader", error })?;
    let r = gspfw::radix3_size(g.image.len() as u64).map_err(|error| Error::Firmware { file: "gsp", error })?;
    let shared = gspfw::shared_layout(QUEUE_BYTES).ok_or(Error::SharedLayout { queue_bytes: QUEUE_BYTES })?.total_bytes as usize;
    Ok(3 * PAGE
        + 3 * LOG_BYTES
        + up(shared)
        + up(g.signature.len().div_ceil(256) * 256)
        + up(b.image.len())
        + 2 * PAGE
        + r.level2_pages as usize * PAGE
        + up(g.image.len()))
}

fn put(buf: &mut [u8], at: usize, bytes: &[u8]) {
    buf[at..at + bytes.len()].copy_from_slice(bytes);
}

/// Lays out and writes everything the GSP boot reads from host memory, in one piece:
/// what nouveau's r535_gsp_oneinit, r535_gsp_libos_init, r535_gsp_rmargs_init,
/// r535_gsp_shared_init, nvkm_gsp_radix3_sg and tu102_gsp_wpr_meta_init allocate apart.
pub fn place(dma: &mut impl Dma, files: &Files, vram_bytes: u64, vga_workspace: Option<(u64, u64)>) -> Result<Placed, Error> {
    let g = gspfw::gsp(files.gsp).map_err(|error| Error::Firmware { file: "gsp", error })?;
    let b = gspfw::bootloader(files.bootloader).map_err(|error| Error::Firmware { file: "bootloader", error })?;
    let total = needed(files)?;
    let phys = dma.phys();
    if phys % PAGE as u64 != 0 {
        return Err(Error::DmaUnaligned { phys });
    }
    if dma.len() < total {
        return Err(Error::DmaTooSmall { needed: total, len: dma.len() });
    }
    let shared = gspfw::shared_layout(QUEUE_BYTES).ok_or(Error::SharedLayout { queue_bytes: QUEUE_BYTES })?;
    let img_len = g.image.len();
    let sig_len = (g.signature.len() + 255) & !255;
    let bl_len = b.image.len();
    let r3 = gspfw::radix3_size(img_len as u64).map_err(|error| Error::Firmware { file: "gsp", error })?;

    let mut at = 0usize;
    let mut next = |len: usize| {
        let o = at;
        at = (o + len).div_ceil(PAGE) * PAGE;
        (o, len)
    };
    let wpr_meta = next(WprMeta::SIZE);
    let libos = next(4 * LibosRegion::SIZE);
    let rmargs = next(RmArgs::SIZE);
    let loginit = next(LOG_BYTES);
    let logintr = next(LOG_BYTES);
    let logrm = next(LOG_BYTES);
    let shared_offset = next(shared.total_bytes as usize).0;
    let signature = next(sig_len);
    let bootloader = next(bl_len);
    let radix3_level0 = next(PAGE);
    let radix3_level1 = next(PAGE);
    let radix3_level2 = next(r3.level2_pages as usize * PAGE);
    let image = next(img_len);
    let addr = |o: usize| phys + o as u64;

    let inputs = wprlayout::Inputs {
        vram_bytes,
        vga_workspace,
        bootloader_bytes: bl_len as u64,
        gsp_image_bytes: img_len as u64,
        signature_bytes: sig_len as u64,
        radix3_address: addr(radix3_level0.0),
        bootloader_address: addr(bootloader.0),
        signature_address: addr(signature.0),
    };
    let layout = wprlayout::layout(&inputs).map_err(Error::Layout)?;

    let mut buf = vec![0u8; total];
    put(&mut buf, image.0, &files.gsp[g.image.clone()]);
    put(&mut buf, signature.0, &files.gsp[g.signature.clone()]);
    put(&mut buf, bootloader.0, &files.bootloader[b.image.clone()]);

    let image_pages: alloc::vec::Vec<u64> = (0..r3.image_pages).map(|i| addr(image.0) + i * PAGE as u64).collect();
    let l2_pages: alloc::vec::Vec<u64> = (0..r3.level2_pages).map(|i| addr(radix3_level2.0) + i * PAGE as u64).collect();
    let t = gspfw::radix3(addr(radix3_level1.0), &l2_pages, &image_pages).map_err(|error| Error::Firmware { file: "gsp", error })?;
    let page = |level: &'static str, p: usize, e: &[u64]| gspfw::radix3_page(e).ok_or(Error::Radix3 { level, page: p });
    put(&mut buf, radix3_level0.0, &page("level 0", 0, &t.level0)?);
    put(&mut buf, radix3_level1.0, &page("level 1", 0, &t.level1)?);
    for p in 0..r3.level2_pages as usize {
        let entries = t.level2_page(p).ok_or(Error::Radix3 { level: "level 2", page: p })?;
        put(&mut buf, radix3_level2.0 + p * PAGE, &page("level 2", p, entries)?);
    }

    // Each log buffer: word 0 is the put pointer (zero), the page addresses from word 1.
    for (o, _) in [loginit, logintr, logrm] {
        for i in 0..LOG_BYTES / PAGE {
            put(&mut buf, o + 8 + 8 * i, &(addr(o) + (i * PAGE) as u64).to_le_bytes());
        }
    }
    let regions = [(loginit.0, LOG_BYTES), (logintr.0, LOG_BYTES), (logrm.0, LOG_BYTES), (rmargs.0, PAGE)];
    for (i, (name, (o, size))) in LIBOS_REGIONS.iter().zip(regions).enumerate() {
        put(&mut buf, libos.0 + i * LibosRegion::SIZE, &LibosRegion::sysmem(name, addr(o), size as u64).to_bytes());
    }
    let args = RmArgs {
        shared_mem_addr: addr(shared_offset),
        page_table_entries: shared.page_table_entries,
        cmd_queue_offset: shared.cmd_queue_offset,
        stat_queue_offset: shared.stat_queue_offset,
        resume: false,
    };
    put(&mut buf, rmargs.0, &args.to_bytes());
    for (i, pte) in shared.page_table(addr(shared_offset)).iter().enumerate() {
        put(&mut buf, shared_offset + 8 * i, &pte.to_le_bytes());
    }
    put(&mut buf, shared_offset + shared.cmd_queue_offset as usize, &shared.command_queue_header());

    let mut meta = wprlayout::meta(&inputs, &layout);
    meta.bootloader_code_offset = b.desc.monitor_code_offset as u64;
    meta.bootloader_data_offset = b.desc.monitor_data_offset as u64;
    meta.bootloader_manifest_offset = b.desc.manifest_offset as u64;
    put(&mut buf, wpr_meta.0, &meta.to_bytes());

    dma.write(0, &buf);
    Ok(Placed {
        wpr_meta, libos, rmargs, loginit, logintr, logrm, shared_offset, shared, signature, bootloader,
        radix3_level0, radix3_level1, radix3_level2, image,
        wpr_meta_address: addr(wpr_meta.0),
        libos_address: addr(libos.0),
        layout,
    })
}
