use vi0_arch::sm70ops::*;

#[test]
fn s2r_tid_x() {
    // word0: opcode 0x919 | PT 7<<12 | dst 0<<16; word2: idx 0x21 at 72..80 -> 0x21<<8
    assert_eq!(s2r(0, SV_TID_X), Ok([0x00007919, 0x00000000, 0x00002100, 0x000FFE00]));
}

#[test]
fn iadd3_regs() {
    // word0: 0x010 | form 1<<9 | 7<<12 | dst 3<<16 | a 1<<24
    // word1: b = 2 at 32..40
    // word2: RZ 0xFF at 64..72, carry1 PT 7<<13 + not bit 16, dst0 7<<17,
    //        dst1 7<<20, carry0 PT 7<<23 + not bit 26
    assert_eq!(iadd3(3, 1, 2), Ok([0x01037210, 0x00000002, 0x07FFE0FF, 0x000FFE00]));
}

#[test]
fn bra_back_to_itself() {
    // -16 bytes from the next instruction: field -4 in 34..82
    // word1 = (-4 << 2) low 32 = 0xFFFFFFF0, word2 bits 0..18 all ones, cond PT 7<<23
    assert_eq!(bra(-16, None), Ok([0x00007947, 0xFFFFFFF0, 0x0383FFFF, 0x000FFE00]));
}

#[test]
fn predicate_out_of_range() {
    assert_eq!(
        predicated(vi0_arch::sm70::nop(), 7, false),
        Err(Error::Predicate { field: "pred", pred: 7 })
    );
}

#[test]
fn shift_out_of_range() {
    assert_eq!(shl_imm(1, 2, 32), Err(Error::Shift { shift: 32 }));
}

#[test]
fn describe_names_ops() {
    let s = describe(&s2r(0, SV_CTAID_X).unwrap());
    assert!(s.contains("00007919"));
    assert!(!describe(&bra(-16, None).unwrap()).is_empty());
}
