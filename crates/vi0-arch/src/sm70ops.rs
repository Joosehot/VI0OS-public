// Portions adapted from Mesa NAK sm70_encode.rs, Copyright (c) 2022 Collabora, Ltd., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! More SM70+ instruction encoders, laid out as NAK's `sm70_encode.rs` lays them
//! out for SM80 and later. Bit n is bit n%32 of word n/32.
//! Every encoder sets the always-true predicate (12..15 = 7, bit 15 = 0) and
//! `crate::sm70::nop()[3]` as the scheduling word.

use core::fmt;
pub use crate::sm70::Inst;

/// NAK_SV_TID_X (nak_private.h).
pub const SV_TID_X: u8 = 0x21;
/// NAK_SV_CTAID_X (nak_private.h).
pub const SV_CTAID_X: u8 = 0x25;
/// set_pred_reg takes 3 bits and 7 is PT (true_reg), so a kernel may use P0..P6.
pub const MAX_PRED: u8 = 6;

/// What did not fit an instruction field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    PairUnaligned { reg: u8 },
    Predicate { field: &'static str, pred: u8 },
    Offset { field: &'static str, value: i64 },
    Shift { shift: u8 },
    SystemValue { value: u8 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} is above R252, the last general register"),
            Error::PairUnaligned { reg } => write!(f, "address register pair must start at an even register, got R{reg}"),
            Error::Predicate { field, pred } => write!(f, "{field} predicate P{pred} is above P{MAX_PRED} (P7 is the always-true PT)"),
            Error::Offset { field, value } => write!(f, "{field} value {value} does not fit its field"),
            Error::Shift { shift } => write!(f, "shift {shift} does not fit a 32-bit shift: at most 31"),
            Error::SystemValue { value } => write!(f, "system value {value:#x} is not known"),
        }
    }
}

/// Predicate comparison of an integer compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp { Lt, Eq, Le, Gt, Ne, Ge }

fn enc_gpr(field: &'static str, reg: u8) -> Result<u32, Error> {
    if reg > crate::sm70::MAX_GPR { Err(Error::Register { field, reg }) } else { Ok(reg as u32) }
}

fn enc_base(op: u32) -> Inst {
    [op | 7 << 12, 0, 0, crate::sm70::nop()[3]]
}

/// OpLd, global space, SM73+ form: opcode 0..12 = 0x981; dst 16..24; address 24..32
/// with the 64-bit bit 90 = 1 (set_reg_addr); uniform address = zero UGPR 63 at 32..38
/// with its 64-bit bit 72 = 1 (set_ureg_addr); offset 40..64 (signed 24 bits);
/// set_rev_pred_src 64..67 = 7 - 7 (PT) = 0 and not bit 67 = 0; set_pred_dst 81..84 = 7;
/// set_mem_access: type 73..76 = 4 (B32), order 77..81 = 7 (Strong GPU, as the store
/// uses; the order a plain load gets is chosen by NAK's caller, not certain here),
/// eviction 84..87 = 1 (Normal); bit 91 = 1 (UGPR mode).
pub fn load_global_32(dst: u8, address_lo: u8, offset: i32) -> Result<Inst, Error> {
    let d = enc_gpr("dst", dst)?;
    let lo = enc_gpr("address", address_lo)?;
    enc_gpr("address", address_lo.saturating_add(1))?;
    if address_lo % 2 != 0 {
        return Err(Error::PairUnaligned { reg: address_lo });
    }
    if !(-0x80_0000..=0x7F_FFFF).contains(&offset) {
        return Err(Error::Offset { field: "offset", value: offset.into() });
    }
    let mut i = enc_base(0x981);
    i[0] |= d << 16 | lo << 24;
    i[1] = 63 | ((offset as u32) & 0xFF_FFFF) << 8;
    i[2] = 1 << 8 | 4 << 9 | 7 << 13 | 7 << 17 | 1 << 20 | 1 << 26 | 1 << 27;
    Ok(i)
}

/// OpIAdd3 through encode_alu(0x010): opcode 0..9, form 9..12, dst 16..24, src0 24..32,
/// src2 = RZ (255) at 64..72; carry inputs set_pred_src(87..90, 90, false) and
/// (77..80, 80, false) = PT with not; overflow set_pred_dst 81..84 = 7, 84..87 = 7.
fn iadd3_with(dst: u8, a: u8, form: u32, src1: u32) -> Result<Inst, Error> {
    let d = enc_gpr("dst", dst)?;
    let s0 = enc_gpr("a", a)?;
    let mut i = enc_base(0x010 | form << 9);
    i[0] |= d << 16 | s0 << 24;
    i[1] = src1;
    i[2] = 0xFF | 7 << 13 | 1 << 16 | 7 << 17 | 7 << 20 | 7 << 23 | 1 << 26;
    Ok(i)
}

/// IADD3 dst = a + b + RZ: form 1, register src1 at 32..40 (encode_alu_reg, abs 62 / neg 63 = 0).
pub fn iadd3(dst: u8, a: u8, b: u8) -> Result<Inst, Error> {
    enc_gpr("dst", dst)?;
    enc_gpr("a", a)?;
    let r = enc_gpr("b", b)?;
    iadd3_with(dst, a, 1, r)
}

/// IADD3 dst = a + imm + RZ: form 4, immediate src1 at 32..64 (encode_alu_imm).
pub fn iadd3_imm(dst: u8, a: u8, imm: u32) -> Result<Inst, Error> {
    iadd3_with(dst, a, 4, imm)
}

/// Shift left as NAK builds it: OpShf { low: src, shift: imm, high: 0, right: false,
/// wrap: true, data_type: I32 } through encode_alu(0x019): form 4, dst 16..24, low 24..32,
/// shift immediate 32..64, high = RZ at 64..72; data type 73..75 = 2 (I32), wrap 75 = 1,
/// right 76 = 0, dst_high 80 = 0. That the builder sets wrap and I32 is taken from NAK's
/// shl helper, which is not among the sources given here.
pub fn shl_imm(dst: u8, src: u8, shift: u8) -> Result<Inst, Error> {
    let d = enc_gpr("dst", dst)?;
    let s = enc_gpr("src", src)?;
    if shift > 31 {
        return Err(Error::Shift { shift });
    }
    let mut i = enc_base(0x019 | 4 << 9);
    i[0] |= d << 16 | s << 24;
    i[1] = shift as u32;
    i[2] = 0xFF | 2 << 9 | 1 << 11;
    Ok(i)
}

/// OpS2R, non-uniform: opcode 0..12 = 0x919, dst 16..24, system value 72..80.
pub fn s2r(dst: u8, system_value: u8) -> Result<Inst, Error> {
    let d = enc_gpr("dst", dst)?;
    let mut i = enc_base(0x919);
    i[0] |= d << 16;
    i[2] = (system_value as u32) << 8;
    Ok(i)
}

// Section 2: ISETP, BRA, the execution predicate, and describe.
// Uses fully qualified alloc paths so that it adds no `use` line that could clash with section 1.

fn s2_gpr(field: &'static str, reg: u8) -> Result<u32, Error> {
    if reg > crate::sm70::MAX_GPR { Err(Error::Register { field, reg }) } else { Ok(reg as u32) }
}

fn s2_pred(field: &'static str, pred: u8) -> Result<u32, Error> {
    if pred > MAX_PRED { Err(Error::Predicate { field, pred }) } else { Ok(pred as u32) }
}

/// OpISetP, non-uniform, immediate second source:
/// `encode_alu(0x00c, None, a, imm, None)`.
/// - opcode 0..9 = 0x00c, form 9..12 = 4 (immediate), predicate 12..15 = 7 (PT).
/// - src0 `a` at 24..32, imm at 32..64 (encode_alu_imm).
/// - low_cmp 68..71 = PT, its not bit 71 = 0 (set_pred_src).
/// - ex 72 = 0; signed 73 (cmp_type I32 = 1).
/// - set_op 74..76 = And (0), the operation that leaves the comparison alone.
/// - cmp 76..79 (set_int_cmp_op: Lt 1, Eq 2, Le 3, Gt 4, Ne 5, Ge 6).
/// - dst 81..84 = `pred_dst`; dst1 84..87 = 7 (PT, unused).
/// - accum 87..90 = PT, its not bit 90 = 0 (true, which leaves the result alone).
pub fn isetp_imm(pred_dst: u8, cmp: Cmp, signed: bool, a: u8, imm: u32) -> Result<Inst, Error> {
    let p = s2_pred("pred_dst", pred_dst)?;
    let a = s2_gpr("a", a)?;
    let c: u32 = match cmp {
        Cmp::Lt => 1,
        Cmp::Eq => 2,
        Cmp::Le => 3,
        Cmp::Gt => 4,
        Cmp::Ne => 5,
        Cmp::Ge => 6,
    };
    let w0 = 0x00c | 4 << 9 | 7 << 12 | a << 24;
    let w2 = 7 << 4 | (signed as u32) << 9 | c << 12 | p << 17 | 7 << 20 | 7 << 23;
    Ok([w0, imm, w2, crate::sm70::nop()[3]])
}

/// OpBra with a predicate condition (not a uniform predicate):
/// - opcode 0..12 = 0x947; .U bit 32 = 0.
/// - Condition predicate at 87..90, its not bit at 90 (set_pred_src). None means PT, not 0.
/// - set_rel_offset(34..82): the offset is counted from the address of the instruction after
///   the branch (target - ip - 4 words, with ip counted in 32-bit words).
///
/// `offset_bytes` must be a multiple of 16. offset_bytes / 4 goes in bits 34..82 as a signed
/// 48-bit value. The execution predicate 12..15 stays PT.
pub fn bra(offset_bytes: i32, pred: Option<(u8, bool)>) -> Result<Inst, Error> {
    if offset_bytes % 16 != 0 {
        return Err(Error::Offset { field: "offset", value: offset_bytes as i64 });
    }
    let v = (offset_bytes / 4) as i64 as u64;
    let (p, neg) = match pred {
        Some((p, n)) => (s2_pred("pred", p)?, n),
        None => (7, false),
    };
    let w1 = (v << 2) as u32;
    let w2 = ((v >> 30) as u32 & 0x3FFFF) | p << 23 | (neg as u32) << 26;
    Ok([0x947 | 7 << 12, w1, w2, crate::sm70::nop()[3]])
}

/// set_pred: the execution predicate is placed at 12..15, with its inverse bit at 15.
/// PT (7) is refused here: MAX_PRED is the highest predicate a kernel may use.
pub fn predicated(inst: Inst, pred: u8, negated: bool) -> Result<Inst, Error> {
    let p = s2_pred("pred", pred)?;
    let mut i = inst;
    i[0] = (i[0] & !(0xF << 12)) | p << 12 | (negated as u32) << 15;
    Ok(i)
}

/// The four words in hex and the operation's name, by opcode bits 0..12
/// (for ALU operations, opcode 0..9 plus form 9..12).
pub fn describe(inst: &Inst) -> alloc::string::String {
    let name = match inst[0] & 0xFFF {
        0x802 => "MOV imm",
        0x986 => "STG.E.32",
        0x981 => "LDG.E.32",
        0x210 => "IADD3",
        0x810 => "IADD3 imm",
        0x819 => "SHF.L imm",
        0x919 => "S2R",
        0x80c => "ISETP imm",
        0x947 => "BRA",
        0x94D => "EXIT",
        0x918 => "NOP",
        _ => "unknown",
    };
    alloc::format!("{:08x} {:08x} {:08x} {:08x}  {}", inst[0], inst[1], inst[2], inst[3], name)
}
