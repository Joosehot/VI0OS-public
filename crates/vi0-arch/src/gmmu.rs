//! The page tables of Pascal-to-Ada GPUs as the MMU walks them, in the format of
//! nouveau's `vmmgp100.c` (`gp100_vmm_desc_12`, `gp100_vmm_pde`, `gp100_vmm_pd0_pde`,
//! `gp100_vmm_pd1_pde`, `gp100_vmm_pgt_pte`), for tables and pages in VRAM.

use alloc::{vec, vec::Vec};
use core::fmt;

/// One level of `struct nvkm_vmm_desc`: index bits, entry size, first address bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelDesc {
    pub bits: u32,
    pub entry_bytes: u32,
    pub shift: u32,
}

/// `gp100_vmm_desc_12` from the root (PD3) down to the 4 KiB page table (SPT).
pub const LEVELS: [LevelDesc; 5] = [
    LevelDesc { bits: 2, entry_bytes: 8, shift: 47 },
    LevelDesc { bits: 9, entry_bytes: 8, shift: 38 },
    LevelDesc { bits: 9, entry_bytes: 8, shift: 29 },
    LevelDesc { bits: 8, entry_bytes: 16, shift: 21 },
    LevelDesc { bits: 9, entry_bytes: 8, shift: 12 },
];
/// The levels reach 49 bits of virtual address.
pub const VA_BITS: u32 = 49;

const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unaligned { what: &'static str, value: u64 },
    OutOfReach { va: u64 },
    AlreadyMapped { va: u64 },
    NoMemory { bytes: usize },
    BadPageShift { shift: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Unaligned { what, value } => write!(f, "the {what} {value:#x} is not on a 4 KiB step"),
            Error::OutOfReach { va } => write!(f, "the virtual address {va:#x} is beyond the {VA_BITS}-bit reach of the page tables"),
            Error::AlreadyMapped { va } => write!(f, "the page at virtual address {va:#x} is already mapped"),
            Error::NoMemory { bytes } => write!(f, "no VRAM left for a {bytes}-byte page table"),
            Error::BadPageShift { shift } => write!(f, "no page table level has entries of 1 << {shift} bytes"),
        }
    }
}

/// The index of `va` in a table of `level` (0 for a level that does not exist).
pub fn index(va: u64, level: usize) -> usize {
    LEVELS.get(level).map_or(0, |l| ((va >> l.shift) & ((1u64 << l.bits) - 1)) as usize)
}

/// Bytes of one table of `level`: (1 << bits) * entry size (root 32, others 4096).
pub fn table_bytes(level: usize) -> usize {
    LEVELS.get(level).map_or(0, |l| (1usize << l.bits) * l.entry_bytes as usize)
}

/// `gp100_vmm_pde` for a table in VRAM: aperture 1 at bits 1..2, address >> 4.
pub fn pde(table_address: u64) -> u64 {
    (table_address >> 4) | (1 << 1)
}

/// `gp100_vmm_pd0_pde` with only the small page table: 16 bytes, big half zero, small half at 8.
pub fn pd0_entry(small_table_address: u64) -> [u8; 16] {
    let mut e = [0u8; 16];
    e[8..].copy_from_slice(&pde(small_table_address).to_le_bytes());
    e
}

/// `gp100_vmm_pgt_pte` for VRAM as `gp100_vmm_valid` types it by default: valid, aperture 0,
/// not volatile, not privileged, read-only at bit 6.
pub fn pte(page_address: u64, read_only: bool) -> u64 {
    pte_with(page_address, read_only, false)
}

/// The same with the privileged bit (bit 5 of `gp100_vmm_valid`'s type): a page only a
/// privileged channel may touch. nouveau maps the graphics context buffers so
/// (`r535_gr_promote_ctx`: `.priv = 1`).
pub fn pte_with(page_address: u64, read_only: bool, privileged: bool) -> u64 {
    (page_address >> 4) | 1 | ((privileged as u64) << 5) | ((read_only as u64) << 6)
}

fn rd(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes(s.try_into().ok()?))
}

fn wr(b: &mut [u8], off: usize, v: u64) {
    if let Some(s) = b.get_mut(off..off + 8) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

/// The tables in VRAM: each with its address, its bytes and whether it changed.
pub struct Tables {
    pub root: u64,
    tables: Vec<(u64, Vec<u8>, bool)>,
}

impl Tables {
    pub fn new(alloc: &mut dyn FnMut(usize) -> Option<u64>) -> Result<Tables, Error> {
        let bytes = table_bytes(0);
        let root = alloc(bytes).ok_or(Error::NoMemory { bytes })?;
        if root % PAGE != 0 {
            return Err(Error::Unaligned { what: "root page table address", value: root });
        }
        Ok(Tables { root, tables: vec![(root, vec![0; bytes], true)] })
    }

    /// The table below entry `va` of table `t` at `level`, made when missing.
    fn child(&mut self, alloc: &mut dyn FnMut(usize) -> Option<u64>, t: usize, level: usize, va: u64) -> Result<usize, Error> {
        let off = index(va, level) * LEVELS[level].entry_bytes as usize + if level == 3 { 8 } else { 0 };
        let e = rd(&self.tables[t].1, off).ok_or(Error::OutOfReach { va })?;
        if e != 0 {
            let addr = (e >> 8) << 12;
            return self.tables.iter().position(|x| x.0 == addr).ok_or(Error::OutOfReach { va });
        }
        let bytes = table_bytes(level + 1);
        let addr = alloc(bytes).ok_or(Error::NoMemory { bytes })?;
        if addr % PAGE != 0 {
            return Err(Error::Unaligned { what: "page table address", value: addr });
        }
        self.tables.push((addr, vec![0; bytes], true));
        let parent = &mut self.tables[t];
        wr(&mut parent.1, off, pde(addr));
        parent.2 = true;
        Ok(self.tables.len() - 1)
    }

    pub fn map(&mut self, alloc: &mut dyn FnMut(usize) -> Option<u64>, va: u64, page_address: u64, pages: u64, read_only: bool) -> Result<(), Error> {
        self.map_with(alloc, va, page_address, pages, read_only, false)
    }

    /// `map`, with the pages privileged or not.
    pub fn map_with(&mut self, alloc: &mut dyn FnMut(usize) -> Option<u64>, va: u64, page_address: u64, pages: u64, read_only: bool, privileged: bool) -> Result<(), Error> {
        if va % PAGE != 0 {
            return Err(Error::Unaligned { what: "va", value: va });
        }
        if page_address % PAGE != 0 {
            return Err(Error::Unaligned { what: "page address", value: page_address });
        }
        let end = pages.checked_mul(PAGE).and_then(|n| va.checked_add(n));
        if end.map_or(true, |e| e > 1u64 << VA_BITS) {
            return Err(Error::OutOfReach { va });
        }
        for p in 0..pages {
            let v = va + p * PAGE;
            let mut t = 0;
            for level in 0..4 {
                t = self.child(alloc, t, level, v)?;
            }
            let off = index(v, 4) * 8;
            if rd(&self.tables[t].1, off) != Some(0) {
                return Err(Error::AlreadyMapped { va: v });
            }
            let pa = page_address.checked_add(p * PAGE).ok_or(Error::OutOfReach { va: v })?;
            let table = &mut self.tables[t];
            wr(&mut table.1, off, pte_with(pa, read_only, privileged));
            table.2 = true;
        }
        Ok(())
    }

    pub fn reserve(&mut self, alloc: &mut dyn FnMut(usize) -> Option<u64>, va: u64, page_shift: u32) -> Result<Vec<(u64, u64, u32)>, Error> {
        let last = LEVELS.iter().position(|l| l.shift == page_shift).ok_or(Error::BadPageShift { shift: page_shift })?;
        if va >= 1u64 << VA_BITS {
            return Err(Error::OutOfReach { va });
        }
        let mut out = vec![(self.root, table_bytes(0) as u64, LEVELS[0].shift)];
        let mut t = 0;
        for level in 0..last {
            t = self.child(alloc, t, level, va)?;
            out.push((self.tables[t].0, table_bytes(level + 1) as u64, LEVELS[level + 1].shift));
        }
        Ok(out)
    }

    pub fn writes(&mut self) -> Vec<(u64, Vec<u8>)> {
        self.tables
            .iter_mut()
            .filter(|t| t.2)
            .map(|t| {
                t.2 = false;
                (t.0, t.1.clone())
            })
            .collect()
    }
}
