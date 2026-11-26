use vi0_arch::bootmem::*;
use vi0_arch::falcon::Dma;

struct Mem { phys: u64, bytes: Vec<u8> }
impl Dma for Mem {
    fn phys(&self) -> u64 { self.phys }
    fn len(&self) -> usize { self.bytes.len() }
    fn write(&mut self, at: usize, b: &[u8]) { self.bytes[at..at + b.len()].copy_from_slice(b); }
}
fn w32(v: &mut Vec<u8>, xs: &[u32]) { for x in xs { v.extend_from_slice(&x.to_le_bytes()); } }
fn elf() -> Vec<u8> {
    let names = b"\0.fwimage\0.fwsignature_ad10x\0.shstrtab\0";
    let mut v = vec![0u8; 64];
    v.extend((0..5000u32).map(|i| i as u8));
    v.extend_from_slice(&[0x22; 24]);
    let names_at = v.len();
    v.extend_from_slice(names);
    let shoff = v.len();
    for (name, kind, off, size) in [(0u32, 0u32, 0usize, 0usize), (1, 1, 64, 5000), (10, 1, 5064, 24), (29, 3, names_at, names.len())] {
        w32(&mut v, &[name, kind]);
        for x in [0u64, 0, off as u64, size as u64, 0, 1] { v.extend_from_slice(&x.to_le_bytes()); }
        v.extend_from_slice(&[0u8; 8]);
    }
    v[..6].copy_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1]);
    v[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
    v[0x3A..0x40].copy_from_slice(&[64, 0, 4, 0, 3, 0]);
    v
}
fn bl() -> Vec<u8> {
    let mut v = Vec::new();
    w32(&mut v, &[0x10DE, 1, 0x100, 24, 108, 64]);
    w32(&mut v, &[5, 56, 4, 60, 4, 101, 102, 0x1234, 0, 8, 8, 16, 24, 32, 1, 201, 202, 203, 204, 64, 0]);
    v.extend(0..64u8);
    v
}
fn rd(m: &Mem, at: usize) -> u64 { u64::from_le_bytes(m.bytes[at..at + 8].try_into().unwrap()) }

#[test]
fn places_everything() {
    let (g, b) = (elf(), bl());
    let files = Files { gsp: &g, bootloader: &b };
    assert_eq!(needed(&files), Ok(0xBB000));
    let mut m = Mem { phys: 0x1_0000_0000, bytes: vec![0xEE; 0xBB000] };
    let p = place(&mut m, &files, 12 << 30, None).unwrap();
    assert_eq!((p.wpr_meta, p.libos, p.rmargs, p.loginit, p.logrm), ((0, 256), (0x1000, 128), (0x2000, 0x50), (0x3000, 0x10000), (0x23000, 0x10000)));
    assert_eq!((p.shared_offset, p.signature, p.bootloader, p.radix3_level0, p.radix3_level2, p.image), (0x33000, (0xB4000, 256), (0xB5000, 64), (0xB6000, 4096), (0xB8000, 4096), (0xB9000, 5000)));
    assert_eq!((p.wpr_meta_address, p.libos_address), (0x1_0000_0000, 0x1_0000_1000));
    assert_eq!((rd(&m, 0x3000), rd(&m, 0x3008), rd(&m, 0x3010)), (0, 0x1_0000_3000, 0x1_0000_4000));
    assert_eq!((rd(&m, 0xB6000), rd(&m, 0xB8008), rd(&m, 0x10)), (0x1_000B_7000, 0x1_000B_A000, 0x1_000B_6000));
    let mut small = Mem { phys: 0x1_0000_0000, bytes: vec![0; 0xBA000] };
    assert_eq!(place(&mut small, &files, 12 << 30, None), Err(Error::DmaTooSmall { needed: 0xBB000, len: 0xBA000 }));
    assert!(matches!(needed(&Files { gsp: &[0u8; 16], bootloader: &b }), Err(Error::Firmware { file: "gsp", .. })));
}
