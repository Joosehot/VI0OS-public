use std::collections::HashMap;
use vi0_arch::booter::*;

fn le(v: &mut Vec<u8>, xs: &[u32]) { for x in xs { v.extend_from_slice(&x.to_le_bytes()); } }

fn file() -> Vec<u8> {
    let mut v = Vec::new();
    le(&mut v, &[0x10DE, 1, 0x200, 24, 160, 96]);
    le(&mut v, &[56, 24, 84, 88, 92, 12, 104, 108, 52]);
    for s in 0..3u8 { v.extend_from_slice(&[0xA0 + s; 8]); }
    le(&mut v, &[56, 4, 2, 1, 3, 3, 0, 16, 48, 48, 2, 16, 32, 16, 0, 1, 2, 3, 4]);
    v.extend((0..96u8).map(|i| i | 0x80));
    v
}

struct Card { regs: HashMap<u32, u32>, writes: Vec<(u32, u32)> }
impl vi0_arch::nvidia::Mmio for Card {
    fn read32(&mut self, o: u32) -> u32 { *self.regs.get(&o).unwrap_or(&0) }
    fn write32(&mut self, o: u32, v: u32) { self.writes.push((o, v)); self.regs.insert(o, v); }
}
struct Clk(u64);
impl vi0_arch::falcon::Clock for Clk { fn micros(&mut self) -> u64 { self.0 += 1; self.0 } }
struct Mem(u64, Vec<u8>);
impl vi0_arch::falcon::Dma for Mem {
    fn phys(&self) -> u64 { self.0 }
    fn len(&self) -> usize { self.1.len() }
    fn write(&mut self, at: usize, b: &[u8]) { self.1[at..at + b.len()].copy_from_slice(b); }
}
fn card(fuse: u32) -> Card { Card { regs: HashMap::from([(0x824148, fuse)]), writes: Vec::new() } }

#[test]
fn prepares_and_sizes() {
    let p = prepare(&mut card(0), &file()).unwrap();
    assert_eq!((p.fuse_register, p.signature, p.load.boot_addr), (0x824148, 2, 16));
    assert_eq!(&p.image[56..64], &[0xA2; 8]);
    // max(image 96, code 16 + one block, data 48 + one block)
    assert_eq!(bytes_needed(&p), 304);
    assert_eq!(prepare(&mut card(4), &file()), Err(Error::NoSignature { fuse_register: 0x824148, fuse: 4, fuse_version: 3, count: 3 }));
}

#[test]
fn refuses_unaligned_dma_without_writing() {
    let p = prepare(&mut card(0), &file()).unwrap();
    let mut c = card(0);
    let r = run(&mut c, &mut Clk(0), &mut Mem(0x1000_0080, vec![0; 4096]), 0, &p, 0x1_2345_6000);
    assert!(matches!(r, Err(Error::DmaBuffer { .. })));
    assert!(c.writes.is_empty());
}
