use vi0_arch::sm70fp::*;
use vi0_arch::sm70ops::Cmp;
use vi0_arch::sm70sched::Kind;

#[test]
fn fadd_word() {
    // opcode 0x021 | form 1<<9 | PT 7<<12 | src0 R1<<24; src1 R2 at 32..40
    assert_eq!(fadd(0, 1, 2), Ok([0x01007221, 0x00000002, 0x00000000, 0x000FFE00]));
}

#[test]
fn fmul_word() {
    // src2 RZ 0xFF at 64..72; 84..87 = 4 -> word 2 bit 20
    assert_eq!(fmul(0, 1, 2), Ok([0x01007220, 0x00000002, 0x004000FF, 0x000FFE00]));
}

#[test]
fn imad_imm_word() {
    // opcode 0x024 | form 4<<9 | PT | dst R3<<16 | src0 R1<<24; imm; src2 R4, pred_dst 7<<17
    assert_eq!(imad_imm(3, 1, 0x10, 4), Ok([0x01037824, 0x00000010, 0x000E0004, 0x000FFE00]));
}

#[test]
fn isetp_word() {
    // low_cmp PT 7<<4, signed 1<<9, Lt 1<<12, P0 at 17, dst1 7<<20, accum 7<<23
    assert_eq!(isetp(0, Cmp::Lt, true, 1, 2), Ok([0x0100720C, 0x00000002, 0x03F01270, 0x000FFE00]));
}

#[test]
fn mov_word() {
    // opcode 0x002 | form 1<<9 | PT; src R5 at 32..40; quad lanes 0xF at 72..76
    assert_eq!(mov(0, 5), Ok([0x00007202, 0x00000005, 0x00000F00, 0x000FFE00]));
}

#[test]
fn errors_and_kinds() {
    assert_eq!(ffma(3, 1, 253, 4), Err(Error::Register { field: "b", reg: 253 }));
    assert_eq!(kind_of(&fadd(0, 1, 2).unwrap()), Some(Kind::Fixed));
    assert_eq!(kind_of(&isetp(0, Cmp::Lt, true, 1, 2).unwrap()), Some(Kind::Compare));
    assert_eq!(kind_of(&[0xFFF, 0, 0, 0]), None);
    assert!(describe(&mov(0, 5).unwrap()).contains("MOV"));
}
