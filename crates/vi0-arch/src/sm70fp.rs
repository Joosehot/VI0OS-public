// Portions adapted from Mesa NAK sm70_encode.rs, Copyright (c) 2022 Collabora, Ltd., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! Floating-point and integer multiply-add encoders for SM70+ (SM80 and later), laid out as
//! NAK's `sm70_encode.rs` lays them out. Bit n is bit n%32 of word n/32. Every encoder sets
//! the always-true predicate (set_pred: 12..15 = 7, 15 = 0) and `crate::sm70::nop()[3]` as
//! the scheduling word. encode_alu: opcode 0..9, form 9..12 (1 = register src1 at 32..40 with
//! abs 62 / neg 63 = 0; 4 = immediate src1 at 32..64), dst 16..24 (set_dst), src0 24..32
//! (abs 73 / neg 72 = 0), src2 64..72 (abs 74 / neg 75 = 0; RZ 255 for Src::ZERO).
//! Fact (a): the encoders of sm70 and sm70ops run on the RTX 4070; these new ones are taken
//! from the reference only and have not been run on the card yet.

/// A register or predicate number that does not fit its field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    Predicate { field: &'static str, pred: u8 },
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} is above R252, the last general register"),
            Error::Predicate { field, pred } => write!(f, "{field} predicate P{pred} is above P{} (P7 is the always-true PT)", crate::sm70ops::MAX_PRED),
        }
    }
}

/// NAK_SV_TID_Y (nak_private.h).
pub const SV_TID_Y: u8 = 0x22;
/// NAK_SV_CTAID_Y (nak_private.h).
pub const SV_CTAID_Y: u8 = 0x26;

fn s1_gpr(field: &'static str, reg: u8) -> Result<u32, Error> {
    if reg > crate::sm70::MAX_GPR { Err(Error::Register { field, reg }) } else { Ok(reg as u32) }
}

/// encode_alu with dst, src0, src1 (register or immediate word) and src2 (register or RZ).
fn s1_alu(op: u32, form: u32, dst: u8, a: u8, src1: u32, src2: u32) -> Result<crate::sm70::Inst, Error> {
    let d = s1_gpr("dst", dst)?;
    let s0 = s1_gpr("a", a)?;
    Ok([op | form << 9 | 7 << 12 | d << 16 | s0 << 24, src1, src2, crate::sm70::nop()[3]])
}

/// OpFAdd, both sources registers: `encode_alu(0x021, dst, a, b, None)`, form 1, b at 32..40,
/// nothing at 64..72. saturate 77 = 0, set_rnd_mode 78..80 = 0 (NearestEven), ftz 80 = 0.
pub fn fadd(dst: u8, a: u8, b: u8) -> Result<crate::sm70::Inst, Error> {
    let b = s1_gpr("b", b)?;
    s1_alu(0x021, 1, dst, a, b, 0)
}

/// OpFMul: `encode_alu(0x020, dst, a, b, Src::ZERO)`, form 1, b at 32..40, RZ (255) at 64..72.
/// dnz 76 = 0, saturate 77 = 0, rnd 78..80 = 0 (NearestEven), ftz 80 = 0, 84..87 = 4 (the
/// reference's fixed value, marked "TODO: PDIV"; its meaning is not given in the sources).
pub fn fmul(dst: u8, a: u8, b: u8) -> Result<crate::sm70::Inst, Error> {
    let b = s1_gpr("b", b)?;
    s1_alu(0x020, 1, dst, a, b, 0xFF | 4 << 20)
}

/// OpFFma dst = a * b + c fused: `encode_alu(0x023, dst, a, b, c)`, form 1, b at 32..40,
/// c at 64..72. dnz 76 = 0, saturate 77 = 0, rnd 78..80 = 0 (NearestEven), ftz 80 = 0.
pub fn ffma(dst: u8, a: u8, b: u8, c: u8) -> Result<crate::sm70::Inst, Error> {
    let b = s1_gpr("b", b)?;
    let c = s1_gpr("c", c)?;
    s1_alu(0x023, 1, dst, a, b, c)
}

/// OpIMad dst = a * b + c (low 32 bits): `encode_alu(0x024, dst, a, b, c)`, form 1, b at
/// 32..40, c at 64..72; set_pred_dst 81..84 = 7 (None); signed 73 = 0. The low 32 bits of a
/// product and sum are the same signed or unsigned, so the choice of 0 does not change them.
pub fn imad(dst: u8, a: u8, b: u8, c: u8) -> Result<crate::sm70::Inst, Error> {
    let b = s1_gpr("b", b)?;
    let c = s1_gpr("c", c)?;
    s1_alu(0x024, 1, dst, a, b, c | 7 << 17)
}

/// OpIMad with an immediate second source: encode_alu's form 4 (src2 a register, src1 an
/// immediate): imm at 32..64, c at 64..72; pred_dst 81..84 = 7; signed 73 = 0.
pub fn imad_imm(dst: u8, a: u8, imm: u32, c: u8) -> Result<crate::sm70::Inst, Error> {
    let c = s1_gpr("c", c)?;
    s1_alu(0x024, 4, dst, a, imm, c | 7 << 17)
}

// Section 2: ISETP (register form), MOV (register), kind_of, describe.
// Fully qualified paths only, so no `use` line can clash with section 1.

fn s2fp_gpr(field: &'static str, reg: u8) -> Result<u32, Error> {
    if reg > crate::sm70::MAX_GPR { Err(Error::Register { field, reg }) } else { Ok(reg as u32) }
}

/// OpISetP, non-uniform, register second source: `encode_alu(0x00c, None, a, b, None)`.
/// opcode 0..9 = 0x00c, form 9..12 = 1 (register src1), predicate 12..15 = 7 (PT);
/// src0 `a` at 24..32, `b` at 32..40 (encode_alu_reg, abs 62 / neg 63 = 0); src2 None (64..72 = 0).
/// low_cmp 68..71 = PT, not 71 = 0; ex 72 = 0; signed 73; set_op 74..76 = And (0);
/// cmp 76..79 (set_int_cmp_op: Lt 1, Eq 2, Le 3, Gt 4, Ne 5, Ge 6);
/// dst 81..84 = `pred_dst`, dst1 84..87 = 7; accum 87..90 = PT, not 90 = 0.
pub fn isetp(pred_dst: u8, cmp: crate::sm70ops::Cmp, signed: bool, a: u8, b: u8) -> Result<crate::sm70::Inst, Error> {
    use crate::sm70ops::Cmp;
    if pred_dst > crate::sm70ops::MAX_PRED {
        return Err(Error::Predicate { field: "pred_dst", pred: pred_dst });
    }
    let a = s2fp_gpr("a", a)?;
    let b = s2fp_gpr("b", b)?;
    let c: u32 = match cmp { Cmp::Lt => 1, Cmp::Eq => 2, Cmp::Le => 3, Cmp::Gt => 4, Cmp::Ne => 5, Cmp::Ge => 6 };
    let w0 = 0x00c | 1 << 9 | 7 << 12 | a << 24;
    let w2 = 7 << 4 | (signed as u32) << 9 | c << 12 | (pred_dst as u32) << 17 | 7 << 20 | 7 << 23;
    Ok([w0, b, w2, crate::sm70::nop()[3]])
}

/// OpMov, non-uniform, register source: `encode_alu(0x002, dst, None, src, None)`.
/// opcode 0..9 = 0x002, form 9..12 = 1, dst 16..24, src at 32..40 (encode_alu_reg),
/// quad_lanes 72..76 = 0xF (all lanes).
pub fn mov(dst: u8, src: u8) -> Result<crate::sm70::Inst, Error> {
    let d = s2fp_gpr("dst", dst)?;
    let s = s2fp_gpr("src", src)?;
    Ok([0x002 | 1 << 9 | 7 << 12 | d << 16, s, 0xF << 8, crate::sm70::nop()[3]])
}

/// Scheduling kind by opcode bits 0..12 (ALU: opcode 0..9 plus form 9..12).
/// sm80_instr_latencies.rs (RegLatencySM80::op_category) gives FADD, FMUL, FFMA and IMAD
/// `CoupledFMA`: fixed latency, no scoreboard (SM80Latency::needs_scoreboards is false), so
/// they are `Fixed`, like MOV, IADD3 and SHF (`CoupledAlu`). ISETP (CoupledAlu, predicate
/// destination) is `Compare`. S2R is `Decoupled` (needs a scoreboard): `Load`, as
/// `crate::kernels` schedules it. LD and ST are `DecoupledAgu`: `Load`, `Store`.
/// BRA and EXIT are `Branch` and `Exit`; NOP (`CoupledDisp64`) is `Nop`. Unknown: None.
pub fn kind_of(inst: &crate::sm70::Inst) -> Option<crate::sm70sched::Kind> {
    use crate::sm70sched::Kind;
    Some(match inst[0] & 0xFFF {
        0x221 | 0x220 | 0x223 | 0x224 | 0x824 | 0x202 | 0x802 | 0x210 | 0x810 | 0x819 => Kind::Fixed,
        0x919 | 0x981 => Kind::Load,
        0x20c | 0x80c => Kind::Compare,
        0x986 => Kind::Store,
        0x947 => Kind::Branch,
        0x94D => Kind::Exit,
        0x918 => Kind::Nop,
        _ => return None,
    })
}

/// The four words in hex and the operation's name; opcodes this module adds are named
/// here, all others go to `crate::sm70ops::describe`.
pub fn describe(inst: &crate::sm70::Inst) -> alloc::string::String {
    let name = match inst[0] & 0xFFF {
        0x221 => "FADD",
        0x220 => "FMUL",
        0x223 => "FFMA",
        0x224 => "IMAD",
        0x824 => "IMAD imm",
        0x20c => "ISETP",
        0x202 => "MOV",
        _ => return crate::sm70ops::describe(inst),
    };
    alloc::format!("{:08x} {:08x} {:08x} {:08x}  {}", inst[0], inst[1], inst[2], inst[3], name)
}
