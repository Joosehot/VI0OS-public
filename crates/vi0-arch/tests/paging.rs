use std::collections::BTreeMap;
use vi0_arch::paging::*;

struct Mem { m: BTreeMap<(u64, usize), u64>, next: u64, left: usize }
impl PhysMem for Mem {
    fn read(&self, t: u64, i: usize) -> u64 { *self.m.get(&(t, i)).unwrap_or(&0) }
    fn write(&mut self, t: u64, i: usize, e: u64) { self.m.insert((t, i), e); }
    fn alloc_table(&mut self) -> Option<u64> {
        if self.left == 0 { return None; }
        self.left -= 1; self.next += 0x1000; Some(self.next)
    }
}
fn mem(left: usize) -> Mem { Mem { m: BTreeMap::new(), next: 0x100_0000, left } }

#[test]
fn basics() {
    assert_eq!(indices(0xFFFF_8000_0000_0000), [256, 0, 0, 0]);
    assert!(!canonical(0x0000_8000_0000_0000));
    assert!(canonical(0xFFFF_8000_0000_0000));
}

#[test]
fn map_translate_unmap() {
    let mut mm = mem(100);
    let mut m = Mapper::new(0x1000, &mut mm);
    m.map(0x40_0000, 0x20_0000, WRITABLE).unwrap();
    assert_eq!(m.translate(0x40_0123), Some(0x20_0123));
    assert_eq!(m.map(0x40_0000, 0x30_0000, 0), Err(MapError::AlreadyMapped));
    assert_eq!(m.map(0x1001, 0x2000, 0), Err(MapError::Misaligned));
    assert_eq!(m.map(0x0000_8000_0000_0000, 0x2000, 0), Err(MapError::NonCanonical));
    m.map_2m(0x20_0000, 0x4000_0000, WRITABLE).unwrap();
    assert_eq!(m.translate(0x21_2345), Some(0x4001_2345));
    assert_eq!(m.unmap(0x20_0000), Ok(0x4000_0000));
    assert_eq!(m.translate(0x20_0000), None);
}

#[test]
fn no_memory_and_identity() {
    let mut mm = mem(1);
    let mut m = Mapper::new(0x1000, &mut mm);
    assert_eq!(m.map(0x40_0000, 0x2000, 0), Err(MapError::NoMemory));
    let mut mm = mem(100);
    let mut m = Mapper::new(0x1000, &mut mm);
    identity_map_2m(&mut m, 1 << 30, WRITABLE).unwrap();
    assert_eq!(m.translate(0x1234_5678), Some(0x1234_5678));
}
