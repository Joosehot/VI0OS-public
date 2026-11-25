#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
pub const PRESENT: u64 = 1;
pub const WRITABLE: u64 = 1 << 1;
pub const USER: u64 = 1 << 2;
pub const WRITE_THROUGH: u64 = 1 << 3;
pub const NO_CACHE: u64 = 1 << 4;
pub const HUGE: u64 = 1 << 7;
pub const GLOBAL: u64 = 1 << 8;
pub const NO_EXECUTE: u64 = 1 << 63;
pub const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

const SIZE_4K: u64 = 0x1000;
const SIZE_2M: u64 = 0x20_0000;

pub fn indices(virt: u64) -> [usize; 4] {
    [
        ((virt >> 39) & 0x1FF) as usize,
        ((virt >> 30) & 0x1FF) as usize,
        ((virt >> 21) & 0x1FF) as usize,
        ((virt >> 12) & 0x1FF) as usize,
    ]
}

pub fn canonical(virt: u64) -> bool {
    let top = virt >> 47;
    top == 0 || top == 0x1_FFFF
}

pub trait PhysMem {
    fn read(&self, table: u64, index: usize) -> u64;
    fn write(&mut self, table: u64, index: usize, entry: u64);
    fn alloc_table(&mut self) -> Option<u64>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    AlreadyMapped,
    NotMapped,
    NoMemory,
    Misaligned,
    NonCanonical,
}

pub struct Mapper<'a, M: PhysMem> {
    root: u64,
    mem: &'a mut M,
}

impl<'a, M: PhysMem> Mapper<'a, M> {
    pub fn new(root: u64, mem: &'a mut M) -> Mapper<'a, M> {
        Mapper { root, mem }
    }

    fn next_table(&mut self, table: u64, index: usize, user: bool) -> Result<u64, MapError> {
        let e = self.mem.read(table, index);
        if e & PRESENT != 0 {
            if e & HUGE != 0 {
                return Err(MapError::AlreadyMapped);
            }
            if user && e & USER == 0 {
                self.mem.write(table, index, e | USER);
            }
            return Ok(e & ADDR_MASK);
        }
        let t = self.mem.alloc_table().ok_or(MapError::NoMemory)?;
        let mut ne = (t & ADDR_MASK) | PRESENT | WRITABLE;
        if user {
            ne |= USER;
        }
        self.mem.write(table, index, ne);
        Ok(t & ADDR_MASK)
    }

    fn map_at(&mut self, virt: u64, phys: u64, flags: u64, depth: usize, size: u64) -> Result<(), MapError> {
        if !canonical(virt) {
            return Err(MapError::NonCanonical);
        }
        if virt % size != 0 || phys % size != 0 {
            return Err(MapError::Misaligned);
        }
        let idx = indices(virt);
        let user = flags & USER != 0;
        let mut t = self.root;
        for &i in idx.iter().take(depth) {
            t = self.next_table(t, i, user)?;
        }
        let i = idx[depth];
        if self.mem.read(t, i) & PRESENT != 0 {
            return Err(MapError::AlreadyMapped);
        }
        let mut e = (phys & ADDR_MASK) | flags | PRESENT;
        if depth == 2 {
            e |= HUGE;
        }
        self.mem.write(t, i, e);
        Ok(())
    }

    pub fn map(&mut self, virt: u64, phys: u64, flags: u64) -> Result<(), MapError> {
        self.map_at(virt, phys, flags, 3, SIZE_4K)
    }

    pub fn map_2m(&mut self, virt: u64, phys: u64, flags: u64) -> Result<(), MapError> {
        self.map_at(virt, phys, flags, 2, SIZE_2M)
    }

    /// Finds the leaf: (table, index, entry, page size).
    fn leaf(&self, virt: u64) -> Option<(u64, usize, u64, u64)> {
        if !canonical(virt) {
            return None;
        }
        let idx = indices(virt);
        let mut t = self.root;
        for (level, &i) in idx.iter().enumerate() {
            let e = self.mem.read(t, i);
            if e & PRESENT == 0 {
                return None;
            }
            if level == 3 || (level >= 1 && e & HUGE != 0) {
                return Some((t, i, e, 1u64 << (39 - 9 * level)));
            }
            t = e & ADDR_MASK;
        }
        None
    }

    pub fn translate(&self, virt: u64) -> Option<u64> {
        let (_, _, e, size) = self.leaf(virt)?;
        Some(((e & ADDR_MASK) & !(size - 1)) + (virt & (size - 1)))
    }

    pub fn unmap(&mut self, virt: u64) -> Result<u64, MapError> {
        if !canonical(virt) {
            return Err(MapError::NonCanonical);
        }
        let (t, i, e, _) = self.leaf(virt).ok_or(MapError::NotMapped)?;
        self.mem.write(t, i, 0);
        Ok(e & ADDR_MASK)
    }

    pub fn flags(&self, virt: u64) -> Option<u64> {
        self.leaf(virt).map(|(_, _, e, _)| e & !ADDR_MASK)
    }
}

pub fn identity_map_2m(mapper: &mut Mapper<'_, impl PhysMem>, bytes: u64, flags: u64) -> Result<(), MapError> {
    let pages = bytes / SIZE_2M + u64::from(bytes % SIZE_2M != 0);
    for p in 0..pages {
        let a = p.checked_mul(SIZE_2M).ok_or(MapError::NonCanonical)?;
        mapper.map_2m(a, a, flags)?;
    }
    Ok(())
}
