use vi0_arch::sm70bits::*;

#[test]
fn lop_imm_and() {
    // opcode 0x012 | form 4 << 9 | PT 7 << 12 | dst R0 << 16 | a R1 << 24;
    // imm 0xFF at 32..64; RZ 0xFF at 64..72, lut 0xC0 at 72..80, 81..84 = 7,
    // carry 87..90 = 7 with not bit 90 = 1.
    assert_eq!(lop_imm(0, 1, 0xFF, Logic::And), Ok([0x01007812, 0x000000FF, 0x078EC0FF, 0x000FFE00]));
}

#[test]
fn luts() {
    assert_eq!(lut(Logic::And), 0xC0);
    assert_eq!(lut(Logic::Or), 0xFC);
    assert_eq!(lut(Logic::Xor), 0x3C);
}

#[test]
fn shr_imm_logical() {
    // opcode 0x019 form 4, dst R1, src R2; shift 4; RZ high, U32 (3) at 73..75, wrap 75, right 76.
    assert_eq!(shr_imm(1, 2, 4, false), Ok([0x02017819, 0x00000004, 0x00001EFF, 0x000FFE00]));
    assert_eq!(shr_imm(0, 1, 32, true), Err(Error::Shift { shift: 32 }));
}

#[test]
fn load_global_matches_32() {
    assert_eq!(load_global(4, 2, 16, 1), Ok(vi0_arch::sm70ops::load_global_32(4, 2, 16).unwrap()));
    assert_eq!(load_global(5, 2, 0, 4), Err(Error::DstUnaligned { reg: 5, words: 4 }));
}

#[test]
fn load_shared_no_register() {
    // opcode 0x984, PT, dst R0, address RZ 0xFF at 24..32; zero UGPR 63 at 32..38;
    // B32 (4) at 73..76; bit 91 = 1.
    assert_eq!(load_shared_32(0, None, 0), Ok([0xFF007984, 0x0000003F, 0x08000800, 0x000FFE00]));
}

#[test]
fn conversion_class() {
    assert_eq!(class(&i2f(0, 1, true).unwrap()), Some(Class::Conversion));
}
