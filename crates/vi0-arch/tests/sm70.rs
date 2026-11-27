use vi0_arch::sm70::*;

// word3 = delay 15 <<9 | wr_bar 7 <<14 | rd_bar 7 <<17 = 0x000FFE00
const DEPS: u32 = 0x000F_FE00;

#[test]
fn mov_imm_fields() {
    // w0: opcode 0x002 | form 4<<9 | pred 7<<12 | dst 1<<16; w1 imm; w2 quad_lanes 0xF<<(72-64)
    assert_eq!(mov_imm(1, 0x1234_5678), Ok([0x0001_7802, 0x1234_5678, 0x0000_0F00, DEPS]));
    assert_eq!(mov_imm(253, 0), Err(Error::Register { reg: 253 }));
}

#[test]
fn store_fields() {
    // w0: 0x986 | pred 7<<12 | addr R2<<24; w1: data R4 | offset 0<<8
    // w2: ureg 63 | bit72 0x100 | B32 4<<9 | order 7<<13 | evict 1<<20 | bit90 | bit91
    assert_eq!(store_global_32(2, 4, 0), Ok([0x0200_7986, 0x0000_0004, 0x0C10_E93F, DEPS]));
    assert_eq!(store_global_32(3, 4, 0), Err(Error::PairUnaligned { reg: 3 }));
    assert_eq!(store_global_32(0, 2, 0x80_0000), Err(Error::Offset { offset: 8_388_608 }));
}

#[test]
fn exit_and_nop() {
    // exit: 0x94d | pred 7<<12; predicate 87..90 = 7 -> 7<<23 in w2
    assert_eq!(exit(), [0x0000_794D, 0, 0x0380_0000, DEPS]);
    assert_eq!(nop(), [0x0000_7918, 0, 0, DEPS]);
}

#[test]
fn program() {
    let p = store_program(0x1_0000_2000, 7).unwrap();
    assert_eq!(p.len(), 20);
    assert_eq!(&p[0..4], &mov_imm(2, 7).unwrap());
    assert_eq!(&p[4..8], &mov_imm(0, 0x2000).unwrap());
    assert_eq!(&p[8..12], &mov_imm(1, 1).unwrap());
    assert_eq!(&p[12..16], &store_global_32(0, 2, 0).unwrap());
    assert_eq!(&p[16..20], &exit());
    assert_eq!(REGISTERS, 3);
    let b = code_bytes(&p);
    assert_eq!(b.len(), 80);
    assert_eq!(&b[0..4], &[0x02, 0x78, 0x02, 0x00]);
    assert_eq!(describe(&p).len(), 5);
}

#[test]
fn register_count_covers_reserved() {
    // ShaderModel70::hw_reserved_gprs = 2: num_gprs = used (3) + 2 = 5
    assert_eq!(RESERVED_GPRS, 2);
    assert_eq!(REGISTER_COUNT, 5);
    assert_eq!(REGISTER_COUNT, REGISTERS + RESERVED_GPRS);
}
