//! y = W * x with W in BF16: uncompressed (`plain`) and as lossless gladiators (`lossless`,
//! `crate::lossless`). Siblings of `crate::ticketmv8`. Fact (a): MOV imm, LDG.32/128, STG, IADD3,
//! SHL/SHR imm, AND imm, IMAD imm, S2R, ISETP imm, BRA, FFMA, FADD, NOP, EXIT ran right on the card;
//! LDG.64, LOP3.OR of two registers and funnel_right have NOT run on the card yet.
//! Fact (b): a NOP before every store. Fact (c): registers = highest GPR + 1 + RESERVED_GPRS.
//! Fact (d): serial schedule by `crate::ticketbase::finish`. Fact (e): a wrong kernel raises no
//! exception, it computes something else: check every row on the host.

use alloc::{format, string::String, vec::Vec};

/// What made a BF16 product impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    NotMultiple { n: u32 },
    Accumulators { accumulators: u8 },
    StreamCrosses4GiB { stream: u64, stream_words: u32 },
    Base(crate::ticketbase::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NotMultiple { n } => write!(f, "n = {n} is not a positive multiple of 16"),
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: must be 1, 2 or 4"),
            Error::StreamCrosses4GiB { stream, stream_words } => write!(f, "stream at {stream:#x} with {stream_words} words passes a 4 GiB boundary"),
            Error::Base(e) => write!(f, "{e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// Where the lossless matrix and the vectors are (see `crate::lossless::Packed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lossless { pub stream: u64, pub offsets: u64, pub table: u64, pub plane: u64, pub x: u64, pub y: u64, pub m: u32, pub n: u32 }

/// Two weights a word, the first in the lower half: what `plain` reads.
pub fn pack_bf16(weights: &[u16]) -> Vec<u32> {
    weights.chunks(2).map(|c| c[0] as u32 | (*c.get(1).unwrap_or(&0) as u32) << 16).collect()
}

/// A round of 8 weights is 24 instructions: 3 a weight.
pub fn plain_weight_instructions() -> u32 { 3 }

/// A round of 16 weights is 358 instructions: 23 a weight, rounded up.
pub fn lossless_weight_instructions() -> u32 { 24 }

/// y = W * x, W uncompressed BF16, one thread a row. Registers: R0 row, R1 round counter,
/// R2:R3 W pointer, R4:R5 x pointer, R6:R7 y address, R8..R11 eight weights, R12..R15
/// accumulators, R16 a weight's float, R24..R31 eight elements of x. Highest R31: count 34.
/// One weight takes 2 instructions (SHL 16 or AND 0xFFFF0000, FFMA) plus its share of the
/// round's loads and loop: 3 (`plain_weight_instructions`). Result = `lossless::row_sum_uncompressed`.
pub fn plain(p: &crate::ticketbase::Product, block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp as fp;
    use crate::sm70ops::{self as ops, Cmp};
    use crate::ticketbase::{check_array, grid};
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    let n = p.n;
    if n == 0 || n % 16 != 0 { return Err(Error::NotMultiple { n }); }
    let bs = Error::Base;
    let row_bytes = 2 * u64::from(n);
    check_array("w", p.w, u64::from(p.m) * row_bytes, 16).map_err(bs)?;
    check_array("x", p.x, 4 * u64::from(n), 16).map_err(bs)?;
    check_array("y", p.y, 4 * u64::from(p.m), 4).map_err(bs)?;
    grid(p.m, block_x).map_err(bs)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let lo = |v: u64| v as u32;
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: Vec<(crate::sm70::Inst, String)> = Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(bs)?;
    let rb = row_bytes as u32;
    l.push((mov_imm(2, lo(p.w)).map_err(e)?, format!("MOV R2, {:#x}", lo(p.w))));
    l.push((fp::imad_imm(2, 0, rb, 2).map_err(f)?, format!("IMAD R2, R0, {rb}, R2")));
    l.push((mov_imm(3, hi(p.w)).map_err(e)?, format!("MOV R3, {:#x}", hi(p.w))));
    l.push((mov_imm(4, lo(p.x)).map_err(e)?, format!("MOV R4, {:#x}", lo(p.x))));
    l.push((mov_imm(5, hi(p.x)).map_err(e)?, format!("MOV R5, {:#x}", hi(p.x))));
    for a in 0..accumulators {
        l.push((mov_imm(12 + a, 0).map_err(e)?, format!("MOV R{}, 0", 12 + a)));
    }
    l.push((mov_imm(1, 0).map_err(e)?, "MOV R1, 0".into()));
    let start = l.len();
    l.push((bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    for q in 0..2u8 {
        let d = 24 + 4 * q;
        l.push((bits::load_global(d, 4, 16 * q as i32, 4).map_err(b)?, format!("LDG.E.128 R{d}, [R4.64+{:#x}]", 16 * q)));
    }
    for j in 0..8u32 {
        let wd = 8 + (j / 2) as u8;
        if j % 2 == 0 {
            l.push((ops::shl_imm(16, wd, 16).map_err(o)?, format!("SHL R16, R{wd}, 16")));
        } else {
            l.push((bits::lop_imm(16, wd, 0xFFFF_0000, Logic::And).map_err(b)?, format!("LOP3.AND R16, R{wd}, 0xffff0000")));
        }
        let acc = 12 + (j % accumulators as u32) as u8;
        let xr = 24 + j as u8;
        l.push((fp::ffma(acc, 16, xr, acc).map_err(f)?, format!("FFMA R{acc}, R16, R{xr}, R{acc}")));
    }
    let rounds = n / 8;
    l.push((ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    l.push((ops::iadd3_imm(4, 4, 32).map_err(o)?, "IADD3 R4, R4, 32, RZ".into()));
    l.push((ops::iadd3_imm(1, 1, 1).map_err(o)?, "IADD3 R1, R1, 1, RZ".into()));
    l.push((ops::isetp_imm(0, Cmp::Lt, false, 1, rounds).map_err(o)?, format!("ISETP.LT.U32 P0, R1, {rounds}")));
    let back = -(((l.len() + 1 - start) * 16) as i32);
    l.push((ops::bra(back, Some((0, false))).map_err(o)?, format!("@P0 BRA {:#06x}", start * 16)));
    if accumulators >= 2 { l.push((fp::fadd(12, 12, 13).map_err(f)?, "FADD R12, R12, R13".into())); }
    if accumulators == 4 {
        l.push((fp::fadd(14, 14, 15).map_err(f)?, "FADD R14, R14, R15".into()));
        l.push((fp::fadd(12, 12, 14).map_err(f)?, "FADD R12, R12, R14".into()));
    }
    l.push((mov_imm(6, lo(p.y)).map_err(e)?, format!("MOV R6, {:#x}", lo(p.y))));
    l.push((fp::imad_imm(6, 0, 4, 6).map_err(f)?, "IMAD R6, R0, 4, R6".into()));
    l.push((mov_imm(7, hi(p.y)).map_err(e)?, format!("MOV R7, {:#x}", hi(p.y))));
    l.push((nop(), "NOP".into()));
    l.push((store_global_32(6, 12, 0).map_err(e)?, "STG.E.32 [R6.64], R12".into()));
    l.push((exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 31, 0).map_err(bs)
}

// Section 2: the lossless kernel. Fully qualified paths only, so no `use` line clashes with section 1.

/// y = W * x with W as lossless gladiators (`crate::lossless`), one thread a row, doing exactly
/// the steps of `crate::lossless::decode_row` for every weight. No shared memory.
/// Registers: R0 row (R1 scratch, then the round counter), R2:R3 plane pointer, R4:R5 x pointer,
/// R6:R7 y address, R8..R11 the 16 sign-and-mantissa bytes, R12..R15 accumulators (+0.0),
/// R16:R17 the row's stream address, R18:R19 the stream word pair's address (R19 = stream high),
/// R20:R21 lo and hi of the 64-bit load, R22 pos, R23 s, R24:R25 the table entry's address
/// (R25 = table high), R26 table low, R27 entry, R28 scratch, R29 exponent, R30 and R31 the
/// float's parts, R32..R47 the round's 16 elements of x. Highest R47: count 50 (fact c).
/// One weight takes 21 instructions (22 for bytes 1..3 of a word); with the plane and x loads,
/// the address steps and the loop's counter, compare and branch, 358 a round of 16: 23 a weight.
/// Fact (a): the 64-bit load, LOP3.OR on two registers and the funnel shift have NOT run on the
/// card; everything else has. Fact (b): a NOP before the store. Fact (d): ticketbase::finish.
/// Fact (e): check every y[row] with `crate::lossless::row_sum`.
pub fn lossless(l: &Lossless, stream_words: u32, block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp as fp;
    use crate::sm70ops::{self as ops, Cmp};
    use crate::ticketbase::{check_array, grid};
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    let (m, n) = (l.m, l.n);
    if n == 0 || n % 16 != 0 { return Err(Error::NotMultiple { n }); }
    if (l.stream & 0xFFFF_FFFF) + 4 * u64::from(stream_words) > 1 << 32 {
        return Err(Error::StreamCrosses4GiB { stream: l.stream, stream_words });
    }
    let bs = Error::Base;
    check_array("stream", l.stream, 4 * u64::from(stream_words), 4).map_err(bs)?;
    check_array("offsets", l.offsets, 4 * (u64::from(m) + 1), 4).map_err(bs)?;
    check_array("table", l.table, 4 * crate::lossless::TABLE_WORDS as u64, 4).map_err(bs)?;
    check_array("plane", l.plane, u64::from(m) * u64::from(n), 16).map_err(bs)?;
    check_array("x", l.x, 4 * u64::from(n), 16).map_err(bs)?;
    check_array("y", l.y, 4 * u64::from(m), 4).map_err(bs)?;
    grid(m, block_x).map_err(bs)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let lo = |v: u64| v as u32;
    let hi = |v: u64| (v >> 32) as u32;
    let mut c: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    crate::ticketbase::row_index(&mut c, 0, 1, block_x).map_err(bs)?;
    c.push((mov_imm(18, lo(l.offsets)).map_err(e)?, alloc::format!("MOV R18, {:#x}", lo(l.offsets))));
    c.push((fp::imad_imm(18, 0, 4, 18).map_err(f)?, "IMAD R18, R0, 4, R18".into()));
    c.push((mov_imm(19, hi(l.offsets)).map_err(e)?, alloc::format!("MOV R19, {:#x}", hi(l.offsets))));
    c.push((ops::load_global_32(16, 18, 0).map_err(o)?, "LDG.E.32 R16, [R18.64]".into()));
    c.push((mov_imm(31, lo(l.stream)).map_err(e)?, alloc::format!("MOV R31, {:#x}", lo(l.stream))));
    c.push((fp::imad_imm(16, 16, 4, 31).map_err(f)?, "IMAD R16, R16, 4, R31".into()));
    c.push((mov_imm(17, hi(l.stream)).map_err(e)?, alloc::format!("MOV R17, {:#x}", hi(l.stream))));
    c.push((mov_imm(19, hi(l.stream)).map_err(e)?, alloc::format!("MOV R19, {:#x}", hi(l.stream))));
    c.push((mov_imm(26, lo(l.table)).map_err(e)?, alloc::format!("MOV R26, {:#x}", lo(l.table))));
    c.push((mov_imm(25, hi(l.table)).map_err(e)?, alloc::format!("MOV R25, {:#x}", hi(l.table))));
    c.push((mov_imm(2, lo(l.plane)).map_err(e)?, alloc::format!("MOV R2, {:#x}", lo(l.plane))));
    c.push((fp::imad_imm(2, 0, n, 2).map_err(f)?, alloc::format!("IMAD R2, R0, {n}, R2")));
    c.push((mov_imm(3, hi(l.plane)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(l.plane))));
    c.push((mov_imm(4, lo(l.x)).map_err(e)?, alloc::format!("MOV R4, {:#x}", lo(l.x))));
    c.push((mov_imm(5, hi(l.x)).map_err(e)?, alloc::format!("MOV R5, {:#x}", hi(l.x))));
    for a in 0..accumulators {
        c.push((mov_imm(12 + a, 0).map_err(e)?, alloc::format!("MOV R{}, 0", 12 + a)));
    }
    c.push((mov_imm(22, 0).map_err(e)?, "MOV R22, 0".into()));
    c.push((mov_imm(1, 0).map_err(e)?, "MOV R1, 0".into()));
    let start = c.len();
    c.push((bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    for q in 0..4u8 {
        let d = 32 + 4 * q;
        c.push((bits::load_global(d, 4, 16 * q as i32, 4).map_err(b)?, alloc::format!("LDG.E.128 R{d}, [R4.64+{:#x}]", 16 * q)));
    }
    for p in 0..16u32 {
        let (wd, sh) = (8 + (p / 4) as u8, 8 * (p % 4));
        let acc = 12 + (p % accumulators as u32) as u8;
        let xr = 32 + p as u8;
        c.push((bits::shr_imm(28, 22, 5, false).map_err(b)?, "SHR.U32 R28, R22, 5".into()));
        c.push((ops::shl_imm(28, 28, 2).map_err(o)?, "SHL R28, R28, 2".into()));
        c.push((ops::iadd3(18, 16, 28).map_err(o)?, "IADD3 R18, R16, R28, RZ".into()));
        // Two loads of 32 bits, not one of 64: a row's word index can be odd, and on the card (run
        // 39) the 64-bit load at an address that was not a multiple of 8 raised "Misaligned Address".
        c.push((ops::load_global_32(20, 18, 0).map_err(o)?, "LDG.E.32 R20, [R18.64]".into()));
        c.push((ops::load_global_32(21, 18, 4).map_err(o)?, "LDG.E.32 R21, [R18.64+0x4]".into()));
        c.push((bits::lop_imm(23, 22, 31, Logic::And).map_err(b)?, "LOP3.AND R23, R22, 0x1f".into()));
        c.push((bits::funnel_right(28, 20, 23, 21).map_err(b)?, "SHF.R.U64 R28, R20, R23, R21".into()));
        c.push((bits::lop_imm(28, 28, 0xFFF, Logic::And).map_err(b)?, "LOP3.AND R28, R28, 0xfff".into()));
        c.push((ops::shl_imm(28, 28, 2).map_err(o)?, "SHL R28, R28, 2".into()));
        c.push((ops::iadd3(24, 26, 28).map_err(o)?, "IADD3 R24, R26, R28, RZ".into()));
        c.push((ops::load_global_32(27, 24, 0).map_err(o)?, "LDG.E.32 R27, [R24.64]".into()));
        c.push((bits::shr_imm(28, 27, 8, false).map_err(b)?, "SHR.U32 R28, R27, 8".into()));
        c.push((ops::iadd3(22, 22, 28).map_err(o)?, "IADD3 R22, R22, R28, RZ".into()));
        c.push((bits::lop_imm(29, 27, 0xFF, Logic::And).map_err(b)?, "LOP3.AND R29, R27, 0xff".into()));
        let src = if sh == 0 { wd } else {
            c.push((bits::shr_imm(30, wd, sh as u8, false).map_err(b)?, alloc::format!("SHR.U32 R30, R{wd}, {sh}")));
            30
        };
        c.push((bits::lop_imm(31, src, 0x7F, Logic::And).map_err(b)?, alloc::format!("LOP3.AND R31, R{src}, 0x7f")));
        c.push((ops::shl_imm(31, 31, 16).map_err(o)?, "SHL R31, R31, 16".into()));
        c.push((ops::shl_imm(30, src, 24).map_err(o)?, alloc::format!("SHL R30, R{src}, 24")));
        c.push((bits::lop_imm(30, 30, 0x8000_0000, Logic::And).map_err(b)?, "LOP3.AND R30, R30, 0x80000000".into()));
        c.push((ops::shl_imm(29, 29, 23).map_err(o)?, "SHL R29, R29, 23".into()));
        c.push((bits::lop(31, 31, 30, Logic::Or).map_err(b)?, "LOP3.OR R31, R31, R30".into()));
        c.push((bits::lop(31, 31, 29, Logic::Or).map_err(b)?, "LOP3.OR R31, R31, R29".into()));
        c.push((fp::ffma(acc, 31, xr, acc).map_err(f)?, alloc::format!("FFMA R{acc}, R31, R{xr}, R{acc}")));
    }
    let rounds = n / 16;
    c.push((ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    c.push((ops::iadd3_imm(4, 4, 64).map_err(o)?, "IADD3 R4, R4, 64, RZ".into()));
    c.push((ops::iadd3_imm(1, 1, 1).map_err(o)?, "IADD3 R1, R1, 1, RZ".into()));
    c.push((ops::isetp_imm(0, Cmp::Lt, false, 1, rounds).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R1, {rounds}")));
    let back = -(((c.len() + 1 - start) * 16) as i32);
    c.push((ops::bra(back, Some((0, false))).map_err(o)?, alloc::format!("@P0 BRA {:#06x}", start * 16)));
    if accumulators >= 2 { c.push((fp::fadd(12, 12, 13).map_err(f)?, "FADD R12, R12, R13".into())); }
    if accumulators == 4 {
        c.push((fp::fadd(14, 14, 15).map_err(f)?, "FADD R14, R14, R15".into()));
        c.push((fp::fadd(12, 12, 14).map_err(f)?, "FADD R12, R12, R14".into()));
    }
    c.push((mov_imm(6, lo(l.y)).map_err(e)?, alloc::format!("MOV R6, {:#x}", lo(l.y))));
    c.push((fp::imad_imm(6, 0, 4, 6).map_err(f)?, "IMAD R6, R0, 4, R6".into()));
    c.push((mov_imm(7, hi(l.y)).map_err(e)?, alloc::format!("MOV R7, {:#x}", hi(l.y))));
    c.push((nop(), "NOP".into()));
    c.push((store_global_32(6, 12, 0).map_err(e)?, "STG.E.32 [R6.64], R12".into()));
    c.push((exit(), "EXIT".into()));
    crate::ticketbase::finish(c, 47, 0).map_err(bs)
}
