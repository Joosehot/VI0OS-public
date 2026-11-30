//! Encoders the ticket kernels need, laid out as NAK's `sm70_encode.rs` encodes them for SM80
//! and later. Source: Mesa's NAK compiler, src/nouveau/compiler/nak/sm70_encode.rs
//! (https://gitlab.freedesktop.org/mesa/mesa), MIT, Copyright (c) 2022 Collabora, Ltd.
//! What was taken: the instruction fields and their bit positions; the code here is our own. Bit n is bit n%32 of word n/32. Every encoder sets the always-true predicate
//! (set_pred: 12..15 = 7, 15 = 0) and `crate::sm70::nop()[3]` as the scheduling word.
//! Fact (a): the encoders of sm70 and sm70ops, and FFMA, FADD and IMAD with an immediate of
//! sm70fp, run on the RTX 4070 as written. The encoders of this module have NOT been run on the
//! card. Fact (b): a wrong encoding stops the whole channel ("Illegal Instruction Encoding"),
//! and a wrong field that still decodes computes something else without any warning.

use core::fmt;
pub use crate::sm70::Inst;

/// What did not fit an instruction field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    Predicate { field: &'static str, pred: u8 },
    Shift { shift: u8 },
    Offset { field: &'static str, value: i64 },
    Words { words: u8 },
    PairUnaligned { reg: u8 },
    DstUnaligned { reg: u8, words: u8 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} is above R252, the last general register"),
            Error::Predicate { field, pred } => write!(f, "{field} predicate P{pred} is above P{} (P7 is the always-true PT)", crate::sm70ops::MAX_PRED),
            Error::Shift { shift } => write!(f, "shift {shift} does not fit a 32-bit shift: at most 31"),
            Error::Offset { field, value } => write!(f, "{field} value {value} does not fit the signed 24-bit field 40..64"),
            Error::Words { words } => write!(f, "a load of {words} words is not possible: 1, 2 or 4"),
            Error::PairUnaligned { reg } => write!(f, "address register pair must start at an even register, got R{reg}"),
            Error::DstUnaligned { reg, words } => write!(f, "destination R{reg} of a {words}-word load must be a multiple of {words}"),
        }
    }
}

/// The two-input logic operations LOP3 is used for here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logic { And, Or, Xor }

/// Latency class (see `class`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class { Alu, Fma, Conversion, Load, Store }

fn b1_gpr(field: &'static str, reg: u8) -> Result<u32, Error> {
    if reg > crate::sm70::MAX_GPR { Err(Error::Register { field, reg }) } else { Ok(reg as u32) }
}

/// LogicOp3::new_lut evaluated on SRC_MASKS x = 0xF0, y = 0xCC (z = 0xAA is unused):
/// And = 0xF0 & 0xCC = 0xC0, Or = 0xF0 | 0xCC = 0xFC, Xor = 0xF0 ^ 0xCC = 0x3C.
pub fn lut(op: Logic) -> u8 {
    match op { Logic::And => 0xC0, Logic::Or => 0xFC, Logic::Xor => 0x3C }
}

/// Logical or arithmetic right shift by an immediate, written as NAK lowers OpShr on SM70+:
/// OpShf { low: src, shift: imm, high: RZ, right: true, wrap: true, data_type: U32 (logical)
/// or I32 (arithmetic) }, encoded by encode_alu(0x019): opcode 0..9 = 0x019, form 9..12 = 4,
/// dst 16..24, low 24..32, shift imm 32..64, high RZ (255) 64..72; data type 73..75 = 3 (U32) or
/// 2 (I32), wrap 75 = 1, right 76 = 1, dst_high 80 = 0. That the lowering uses wrap = true, as
/// `crate::sm70ops::shl_imm` does, comes from NAK's builder, which is not among the given sources.
/// Since the shift is at most 31, wrap and clamp give the same result here.
/// RUN ON THE CARD (T6, 2026-12-01): `signed = true` gave a LOGICAL shift (-47569 >> 12 came out
/// as 0xFFFF4..., not -12). Do not use the signed form; the unsigned form is right.
pub fn shr_imm(dst: u8, src: u8, shift: u8, signed: bool) -> Result<Inst, Error> {
    let d = b1_gpr("dst", dst)?;
    let s = b1_gpr("src", src)?;
    if shift > 31 {
        return Err(Error::Shift { shift });
    }
    let dt: u32 = if signed { 2 } else { 3 };
    Ok([0x019 | 4 << 9 | 7 << 12 | d << 16 | s << 24, shift as u32,
        0xFF | dt << 9 | 1 << 11 | 1 << 12, crate::sm70::nop()[3]])
}

/// The low 32 bits of the 64-bit number high:low shifted right by the value of a register (taken
/// modulo 64): OpShf { low, shift: a register, high, right: true, wrap: true, data_type: U64,
/// dst_high: false }, encoded by encode_alu(0x019) in its register form: opcode 0..9 = 0x019,
/// form 9..12 = 1, dst 16..24, low 24..32, the shift's register 32..40, high 64..72, data type
/// 73..75 = 1 (U64), wrap 75 = 1, right 76 = 1, dst_high 80 = 0. With a shift of 0..31 this is
/// "the next 32 bits of a bit stream from bit `shift` of `low`". NEVER RUN ON THE CARD: the
/// register form of the shift and the 64-bit data type are both new there.
pub fn funnel_right(dst: u8, low: u8, shift: u8, high: u8) -> Result<Inst, Error> {
    let d = b1_gpr("dst", dst)?;
    let l = b1_gpr("low", low)?;
    let s = b1_gpr("shift", shift)?;
    let h = b1_gpr("high", high)?;
    Ok([0x019 | 1 << 9 | 7 << 12 | d << 16 | l << 24, s, h | 1 << 9 | 1 << 11 | 1 << 12, crate::sm70::nop()[3]])
}

/// OpLop3, encoded by encode_alu(0x012, dst, a, src1, RZ). The fields: opcode 0..9 = 0x012,
/// form 9..12 (4 for an immediate src1 at 32..64, 1 for a register src1 at 32..40), dst 16..24,
/// a 24..32, src2 RZ (255) at 64..72, lut 72..80, .PAND 80 = 0, 81..84 = 7. The input predicate
/// set_pred_src(87..90, 90, False) gives PT with not: 87..90 = 7 and 90 = 1.
fn b1_lop(dst: u8, a: u8, form: u32, src1: u32, op: Logic) -> Result<Inst, Error> {
    let d = b1_gpr("dst", dst)?;
    let s0 = b1_gpr("a", a)?;
    Ok([0x012 | form << 9 | 7 << 12 | d << 16 | s0 << 24, src1,
        0xFF | (lut(op) as u32) << 8 | 7 << 17 | 7 << 23 | 1 << 26, crate::sm70::nop()[3]])
}

/// LOP3 dst = a op imm (form 4, the immediate at 32..64). The fields are those of `b1_lop`.
pub fn lop_imm(dst: u8, a: u8, imm: u32, op: Logic) -> Result<Inst, Error> {
    b1_lop(dst, a, 4, imm, op)
}

/// LOP3 dst = a op b (form 1, b at 32..40, abs 62 / neg 63 = 0). The fields are those of `b1_lop`.
pub fn lop(dst: u8, a: u8, b: u8, op: Logic) -> Result<Inst, Error> {
    b1_gpr("dst", dst)?;
    b1_gpr("a", a)?;
    let r = b1_gpr("b", b)?;
    b1_lop(dst, a, 1, r, op)
}

/// OpSel, encoded by encode_alu(0x007, dst, srcs[0] = a, srcs[1] = b, None). The fields: opcode
/// 0..9 = 0x007, form 9..12 = 1, dst 16..24, a 24..32, b 32..40, 64..72 = 0. The condition is
/// set_pred_src(87..90, 90): the predicate at 87..90, `negated` at 90. When the condition is
/// true, the reference's srcs[0] (a) is chosen. Its legalize swaps the two sources and adds a
/// bnot to the condition, which keeps that rule.
pub fn sel(dst: u8, pred: u8, negated: bool, a: u8, b: u8) -> Result<Inst, Error> {
    let d = b1_gpr("dst", dst)?;
    let s0 = b1_gpr("a", a)?;
    let s1 = b1_gpr("b", b)?;
    if pred > crate::sm70ops::MAX_PRED {
        return Err(Error::Predicate { field: "pred", pred });
    }
    Ok([0x007 | 1 << 9 | 7 << 12 | d << 16 | s0 << 24, s1,
        (pred as u32) << 23 | (negated as u32) << 26, crate::sm70::nop()[3]])
}

// Section 2: I2F, F2F, wide global loads and shared memory access.
// Fully qualified paths only, so no `use` line can clash with the other sections.

fn s2b_gpr(field: &'static str, reg: u8) -> Result<u32, Error> {
    if reg > crate::sm70::MAX_GPR { Err(Error::Register { field, reg }) } else { Ok(reg as u32) }
}

fn s2b_off(offset: i32) -> Result<u32, Error> {
    if !(-0x80_0000..=0x7F_FFFF).contains(&offset) {
        return Err(Error::Offset { field: "offset", value: offset as i64 });
    }
    Ok((offset as u32) & 0xFF_FFFF)
}

/// encode_alu with no src0 and a register src1: form 1, dst 16..24, src at 32..40.
fn s2b_unary(op: u32, dst: u8, src: u8, w2: u32) -> Result<Inst, Error> {
    let d = s2b_gpr("dst", dst)?;
    let s = s2b_gpr("src", src)?;
    Ok([op | 1 << 9 | 7 << 12 | d << 16, s, w2, crate::sm70::nop()[3]])
}

/// OpI2F, 32-bit integer to 32-bit float: `encode_alu(0x106, dst, None, src, None)`, form 1,
/// dst 16..24, src 32..40 (abs 62 / neg 63 = 0); subop 60..62 = 0; signed 74;
/// dst size 75..77 = log2(4 bytes) = 2; set_rnd_mode 78..80 = 0 (NearestEven);
/// src size 84..86 = 2. Reference only: not yet run on the card (fact b: a wrong field is silent).
pub fn i2f(dst: u8, src: u8, signed: bool) -> Result<Inst, Error> {
    s2b_unary(0x106, dst, src, (signed as u32) << 10 | 2 << 11 | 2 << 20)
}

/// OpF2F, F16 (low half, swizzle 60..62 = 0) to F32: `encode_alu_base(0x104, ...)`, form 1,
/// dst 16..24, src 32..40; dst size 75..77 = 2; rnd 78..80 = 0 (NearestEven); ftz 80 = 0;
/// src size 84..86 = log2(2 bytes) = 1. Reference only: not yet run on the card.
pub fn f2f_16_to_32(dst: u8, src: u8) -> Result<Inst, Error> {
    s2b_unary(0x104, dst, src, 2 << 11 | 1 << 20)
}

/// OpF2F, F32 to F16 in the low half: as `f2f_16_to_32`, with dst size 75..77 = 1 and src size
/// 84..86 = 2. Reference only: not yet run on the card.
pub fn f2f_32_to_16(dst: u8, src: u8) -> Result<Inst, Error> {
    s2b_unary(0x104, dst, src, 1 << 11 | 2 << 20)
}

/// OpLd, global, SM73+ form, as `crate::sm70ops::load_global_32` (fact a: that one runs on the
/// card) except mem type 73..76 (set_mem_type): B32 = 4, B64 = 5, B128 = 6 for words 1, 2, 4.
/// opcode 0x981; dst 16..24; address 24..32, 64-bit bit 90; zero UGPR 63 at 32..38, its 64-bit
/// bit 72; offset 40..64; rev pred 64..67 = 0, not 67 = 0; pred dst 81..84 = 7; order 77..81 = 7;
/// eviction 84..87 = 1; bit 91 = 1. Alignment: the sources given hold no assertion on a wide
/// dst's alignment; a dst that is not a multiple of `words` is refused anyway, as the safe choice.
/// The B64 and B128 forms are from the reference only and have not been run on the card.
pub fn load_global(dst: u8, address_lo: u8, offset: i32, words: u8) -> Result<Inst, Error> {
    let ty: u32 = match words { 1 => 4, 2 => 5, 4 => 6, _ => return Err(Error::Words { words }) };
    let d = s2b_gpr("dst", dst)?;
    s2b_gpr("dst", dst.saturating_add(words - 1))?;
    if dst % words != 0 {
        return Err(Error::DstUnaligned { reg: dst, words });
    }
    let lo = s2b_gpr("address", address_lo)?;
    s2b_gpr("address", address_lo.saturating_add(1))?;
    if address_lo % 2 != 0 {
        return Err(Error::PairUnaligned { reg: address_lo });
    }
    let off = s2b_off(offset)?;
    Ok([
        0x981 | 7 << 12 | d << 16 | lo << 24,
        63 | off << 8,
        1 << 8 | ty << 9 | 7 << 13 | 7 << 17 | 1 << 20 | 1 << 26 | 1 << 27,
        crate::sm70::nop()[3],
    ])
}

/// OpLd, MemSpace::Shared, 32 bits: opcode 0x984; dst 16..24; address 24..32 (set_reg_src, RZ
/// 255 if None); zero UGPR 63 at 32..38 (set_ureg_src); offset 40..64; mem type 73..76 = 4 (B32);
/// stride 78..80 = 0 (X1); bit 87 = 0; bit 91 = 1. No order or eviction fields. Reference only.
pub fn load_shared_32(dst: u8, address: Option<u8>, offset: i32) -> Result<Inst, Error> {
    let d = s2b_gpr("dst", dst)?;
    let a = match address { Some(r) => s2b_gpr("address", r)?, None => 255 };
    let off = s2b_off(offset)?;
    Ok([0x984 | 7 << 12 | d << 16 | a << 24, 63 | off << 8, 4 << 9 | 1 << 27, crate::sm70::nop()[3]])
}

/// A shared-memory load of 1, 2 or 4 words into registers in a row: `load_shared_32` with the
/// mem type 73..76 = 4 (B32), 5 (B64) or 6 (B128), as `load_global` sets it for a global load.
/// The address plus the offset must be a multiple of the load's size (the card raised
/// "Misaligned Address" for a 64-bit global load at an address that was not, run 39). The 64- and
/// 128-bit shared loads have run on the card (2026-11-29: ccshape, all 25 tile shapes right, the
/// champion 128x256x8 loads a with LDS.64).
pub fn load_shared(dst: u8, address: Option<u8>, offset: i32, words: u8) -> Result<Inst, Error> {
    let ty: u32 = match words { 1 => 4, 2 => 5, 4 => 6, _ => return Err(Error::Words { words }) };
    let d = s2b_gpr("dst", dst)?;
    s2b_gpr("dst", dst.saturating_add(words - 1))?;
    let a = match address { Some(r) => s2b_gpr("address", r)?, None => 255 };
    let off = s2b_off(offset)?;
    Ok([0x984 | 7 << 12 | d << 16 | a << 24, 63 | off << 8, ty << 9 | 1 << 27, crate::sm70::nop()[3]])
}

/// OpSt, MemSpace::Shared, 32 bits: opcode 0x988; address 24..32 (RZ 255 if None); data 32..40;
/// offset 40..64; zero UGPR 63 at 64..70; mem type 73..76 = 4; stride 78..80 = 0; bit 91 = 1.
/// No order or eviction fields. Reference only: not yet run on the card.
pub fn store_shared_32(address: Option<u8>, value: u8, offset: i32) -> Result<Inst, Error> {
    let a = match address { Some(r) => s2b_gpr("address", r)?, None => 255 };
    let v = s2b_gpr("value", value)?;
    let off = s2b_off(offset)?;
    Ok([0x988 | 7 << 12 | a << 24, v | off << 8, 63 | 4 << 9 | 1 << 27, crate::sm70::nop()[3]])
}

/// A shared-memory store of 1, 2 or 4 words from registers in a row: `store_shared_32` with the
/// mem type 73..76 = 4 (B32), 5 (B64) or 6 (B128), as `load_shared` sets it. The address plus the
/// offset must be a multiple of the store's size, and the first register a multiple of the words
/// (as the card requires of loads, runs 39 and 49). THE 64- AND 128-BIT SHARED STORES HAVE NOT RUN
/// ON THE CARD.
pub fn store_shared(address: Option<u8>, value: u8, offset: i32, words: u8) -> Result<Inst, Error> {
    let ty: u32 = match words { 1 => 4, 2 => 5, 4 => 6, _ => return Err(Error::Words { words }) };
    let a = match address { Some(r) => s2b_gpr("address", r)?, None => 255 };
    let v = s2b_gpr("value", value)?;
    s2b_gpr("value", value.saturating_add(words - 1))?;
    let off = s2b_off(offset)?;
    Ok([0x988 | 7 << 12 | a << 24, v | off << 8, 63 | ty << 9 | 1 << 27, crate::sm70::nop()[3]])
}

// Section 3: class, uses, describe. Fully qualified paths only, so no `use` line clashes.

/// The key of an instruction: opcode bits 0..12 (ALU: opcode 0..9 plus form 9..12).
/// Ops that share a key with other modules are told apart by their fields:
/// - SHF 0x819 counts as this module's only with right (bit 76) = 1.
/// - LDG 0x981 counts only with mem type 73..76 = 4, 5 or 6.
/// LDS 0x984 and STS 0x988 have opcodes of their own.
fn s3_key(inst: &Inst) -> Option<u32> {
    let op = inst[0] & 0xFFF;
    let ok = match op {
        0x812 | 0x212 | 0x219 | 0x207 | 0x306 | 0x304 | 0x984 | 0x988 => true,
        0x819 => inst[2] >> 12 & 1 == 1,
        0x981 => matches!(inst[2] >> 9 & 7, 4..=6),
        _ => false,
    };
    if ok { Some(op) } else { None }
}

/// Latency class (RegLatencySM80::op_category of sm80_instr_latencies.rs) of this module's ops:
/// - LOP3, SHF (SHR), SEL: `CoupledAlu` -> Alu. Fixed latency, no scoreboard.
/// - I2F, F2F: `Decoupled` ("Conversion functions all decoupled") -> Conversion. They need a
///   scoreboard (SM80Latency::needs_scoreboards, called by ShaderModel70::op_needs_scoreboard).
/// - LD global and LD shared: `DecoupledAgu` -> Load. Scoreboard needed.
/// - ST shared: `DecoupledAgu` -> Store. Scoreboard needed.
/// None for any other instruction.
pub fn class(inst: &Inst) -> Option<Class> {
    Some(match s3_key(inst)? {
        0x812 | 0x212 | 0x819 | 0x219 | 0x207 => Class::Alu,
        0x306 | 0x304 => Class::Conversion,
        0x981 | 0x984 => Class::Load,
        _ => Class::Store,
    })
}

/// Registers and predicates read and written, decoded by the encoders' bit ranges:
/// dst 16..24, src0 / address 24..32, src1 / data 32..40, src2 64..72, SEL condition 87..90,
/// execution predicate 12..15.
/// - LDG reads both registers of its address pair and writes 1, 2 or 4 registers
///   (mem type 4, 5, 6).
/// - Conversions get `Kind::Load`, as S2R (also Decoupled) does in crate::sm70fp::kind_of.
/// RZ (255) and PT (7) are not listed.
pub fn uses(inst: &Inst) -> Option<crate::sm70timed::Uses> {
    use crate::sm70sched::Kind;
    let op = s3_key(inst)?;
    let dst = (inst[0] >> 16 & 0xFF) as u8;
    let s0 = (inst[0] >> 24 & 0xFF) as u8;
    let s1 = (inst[1] & 0xFF) as u8;
    let s2 = (inst[2] & 0xFF) as u8;
    let mut pr = alloc::vec::Vec::new();
    let ep = (inst[0] >> 12 & 7) as u8;
    if ep != 7 {
        pr.push(ep);
    }
    let (kind, mut r, mut w): (Kind, alloc::vec::Vec<u8>, alloc::vec::Vec<u8>) = match op {
        0x212 | 0x219 => (Kind::Fixed, alloc::vec![s0, s1, s2], alloc::vec![dst]),
        0x812 | 0x819 => (Kind::Fixed, alloc::vec![s0, s2], alloc::vec![dst]),
        0x207 => {
            pr.push((inst[2] >> 23 & 7) as u8);
            (Kind::Fixed, alloc::vec![s0, s1], alloc::vec![dst])
        }
        0x306 | 0x304 => (Kind::Load, alloc::vec![s1], alloc::vec![dst]),
        0x981 => {
            let n: u8 = match inst[2] >> 9 & 7 { 4 => 1, 5 => 2, _ => 4 };
            (Kind::Load, alloc::vec![s0, s0.wrapping_add(1)], (0..n).map(|k| dst.wrapping_add(k)).collect())
        }
        0x984 => {
            let n: u8 = match inst[2] >> 9 & 7 { 5 => 2, 6 => 4, _ => 1 };
            (Kind::Load, alloc::vec![s0], (0..n).map(|k| dst.wrapping_add(k)).collect())
        }
        0x988 => {
            let n: u8 = match inst[2] >> 9 & 7 { 5 => 2, 6 => 4, _ => 1 };
            let mut r = alloc::vec![s0];
            r.extend((0..n).map(|k| s1.wrapping_add(k)));
            (Kind::Store, r, alloc::vec::Vec::new())
        }
        _ => (Kind::Store, alloc::vec![s0, s1], alloc::vec::Vec::new()),
    };
    r.retain(|&x| x != 255);
    w.retain(|&x| x != 255);
    pr.retain(|&p| p != 7);
    Some(crate::sm70timed::Uses { kind, reads: r, writes: w, pred_reads: pr, pred_writes: alloc::vec::Vec::new() })
}

/// The four words in hex and the operation's name; others go to crate::sm70fp::describe.
pub fn describe(inst: &Inst) -> alloc::string::String {
    let name = match s3_key(inst) {
        Some(0x812) => "LOP3 imm",
        Some(0x212) => "LOP3",
        Some(0x819) => "SHF.R imm",
        Some(0x219) => "SHF.R.U64 by a register",
        Some(0x207) => "SEL",
        Some(0x306) => "I2F",
        Some(0x304) => if inst[2] >> 11 & 3 == 2 { "F2F.F32.F16" } else { "F2F.F16.F32" },
        Some(0x981) => match inst[2] >> 9 & 7 { 4 => "LDG.E.32", 5 => "LDG.E.64", _ => "LDG.E.128" },
        Some(0x984) => "LDS.32",
        Some(0x988) => match inst[2] >> 9 & 7 { 5 => "STS.64", 6 => "STS.128", _ => "STS.32" },
        _ => return crate::sm70fp::describe(inst),
    };
    alloc::format!("{:08x} {:08x} {:08x} {:08x}  {}", inst[0], inst[1], inst[2], inst[3], name)
}
