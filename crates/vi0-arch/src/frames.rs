#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
pub const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    Usable,
    BootServices,
    Loader,
    Reserved,
    AcpiReclaim,
    AcpiNvs,
    Mmio,
    Unusable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub start: u64,
    pub pages: u64,
    pub kind: RegionKind,
}

pub fn uefi_kind(memory_type: u32) -> RegionKind {
    match memory_type {
        7 => RegionKind::Usable,
        3 | 4 => RegionKind::BootServices,
        1 | 2 => RegionKind::Loader,
        9 => RegionKind::AcpiReclaim,
        10 => RegionKind::AcpiNvs,
        11 | 12 => RegionKind::Mmio,
        8 => RegionKind::Unusable,
        _ => RegionKind::Reserved,
    }
}

pub fn free_kind(k: RegionKind) -> bool {
    matches!(k, RegionKind::Usable | RegionKind::BootServices)
}

fn end_of(r: &Region) -> u64 {
    r.start.saturating_add(r.pages.saturating_mul(PAGE))
}

pub fn usable_bytes(map: &[Region]) -> u64 {
    let mut v: Vec<(u64, u64)> = map
        .iter()
        .filter(|r| free_kind(r.kind))
        .map(|r| (r.start, end_of(r)))
        .collect();
    v.sort();
    let mut total = 0u64;
    let mut cur: Option<(u64, u64)> = None;
    for (s, e) in v {
        match cur {
            Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))),
            Some((cs, ce)) => {
                total = total.saturating_add(ce - cs);
                cur = Some((s, e));
            }
            None => cur = Some((s, e)),
        }
    }
    if let Some((cs, ce)) = cur {
        total = total.saturating_add(ce - cs);
    }
    total
}

pub fn bitmap_words(map: &[Region]) -> usize {
    let end = map.iter().filter(|r| free_kind(r.kind)).map(end_of).max().unwrap_or(0);
    let frames = end / PAGE + if end % PAGE != 0 { 1 } else { 0 };
    ((frames + 63) / 64) as usize
}

pub struct FrameAllocator<'a> {
    bitmap: &'a mut [u64],
    next_word: usize,
    free: u64,
}

impl<'a> FrameAllocator<'a> {
    pub fn new(map: &[Region], bitmap: &'a mut [u64]) -> FrameAllocator<'a> {
        for w in bitmap.iter_mut() {
            *w = u64::MAX;
        }
        let nbits = (bitmap.len() as u64).saturating_mul(64);
        for r in map.iter().filter(|r| free_kind(r.kind)) {
            let s = r.start / PAGE;
            let e = (end_of(r) / PAGE).min(nbits);
            for f in s..e {
                bitmap[(f / 64) as usize] &= !(1u64 << (f % 64));
            }
        }
        if let Some(w) = bitmap.first_mut() {
            *w |= 1;
        }
        let free = bitmap.iter().map(|w| w.count_zeros() as u64).sum();
        FrameAllocator { bitmap, next_word: 0, free }
    }

    fn nbits(&self) -> u64 {
        (self.bitmap.len() as u64).saturating_mul(64)
    }

    fn used(&self, f: u64) -> bool {
        f >= self.nbits() || self.bitmap[(f / 64) as usize] & (1u64 << (f % 64)) != 0
    }

    fn mark(&mut self, f: u64) {
        if !self.used(f) {
            self.bitmap[(f / 64) as usize] |= 1u64 << (f % 64);
            self.free -= 1;
        }
    }

    pub fn alloc(&mut self) -> Option<u64> {
        let n = self.bitmap.len();
        for k in 0..n {
            let w = (self.next_word + k) % n;
            if self.bitmap[w] != u64::MAX {
                let f = w as u64 * 64 + self.bitmap[w].trailing_ones() as u64;
                self.mark(f);
                self.next_word = w;
                return Some(f * PAGE);
            }
        }
        None
    }

    pub fn alloc_contiguous(&mut self, pages: u64, align_pages: u64) -> Option<u64> {
        let a = align_pages.max(1);
        let nbits = self.nbits();
        if pages == 0 {
            return None;
        }
        let mut i = 0u64;
        while i.checked_add(pages)? <= nbits {
            match (i..i + pages).find(|&f| self.used(f)) {
                None => {
                    for f in i..i + pages {
                        self.mark(f);
                    }
                    return Some(i * PAGE);
                }
                Some(j) => i = (j / a).checked_add(1)?.checked_mul(a)?,
            }
        }
        None
    }

    pub fn free(&mut self, addr: u64) {
        let f = addr / PAGE;
        if addr % PAGE != 0 || f >= self.nbits() || !self.used(f) {
            return;
        }
        self.bitmap[(f / 64) as usize] &= !(1u64 << (f % 64));
        self.free += 1;
        self.next_word = self.next_word.min((f / 64) as usize);
    }

    pub fn reserve(&mut self, addr: u64, pages: u64) {
        let s = addr / PAGE;
        let e = s.saturating_add(pages).min(self.nbits());
        for f in s..e {
            self.mark(f);
        }
    }

    pub fn free_frames(&self) -> u64 {
        self.free
    }

    pub fn is_free(&self, addr: u64) -> bool {
        addr % PAGE == 0 && !self.used(addr / PAGE)
    }
}
