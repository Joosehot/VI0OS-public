//! y = W * x with W as 8-bit tickets: the kernel of `crate::ticketmv` way Booth, for tickets of
//! one byte. A bag of 128 bits holds 16 tickets (ticket p is byte p, from the lowest bit of word 0),
//! the codebook has 256 values in the block's shared memory, and a row of n weights is n / 4 words.
//! Fact (a): every instruction used is one `crate::ticketmv` uses, and all of them ran right on the card.
//! Fact (b): a NOP stands right before every store. Fact (c): registers = highest GPR + 1 +
//! RESERVED_GPRS. Fact (d): serial schedule by `crate::ticketbase::finish`. Fact (e): a wrong
//! kernel raises no exception, it computes something else: check rows with `row_sum`.

use alloc::{format, string::String, vec::Vec};

/// Tickets in one bag.
pub const BAG_WEIGHTS: u32 = 16;
/// Values in the codebook.
pub const LEVELS: usize = 256;

/// What made the product impossible to build or check.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    NotMultiple { n: u32 },
    Codebook { needed: usize, given: usize },
    Accumulators { accumulators: u8 },
    TooFewWords { needed: usize, given: usize },
    TooFewValues { needed: usize, given: usize },
    Base(crate::ticketbase::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NotMultiple { n } => write!(f, "n = {n} is not a positive multiple of 16, the tickets in one bag"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but 8-bit tickets need exactly {needed}"),
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: must be 1, 2 or 4"),
            Error::TooFewWords { needed, given } => write!(f, "{given} words of bags given, but the row needs {needed}"),
            Error::TooFewValues { needed, given } => write!(f, "{given} values of x given, but the row needs {needed}"),
            Error::Base(e) => write!(f, "{e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// Words one row of n weights takes: n / 4; n must be a positive multiple of 16.
pub fn row_words(n: u32) -> Result<u32, Error> {
    if n == 0 || n % BAG_WEIGHTS != 0 { return Err(Error::NotMultiple { n }); }
    Ok(n / 4)
}

/// Ticket `position` (0..16, taken mod 16) of a bag: its byte of that number.
pub fn ticket(bag: &[u32; 4], position: u32) -> u8 {
    let p = position & 15;
    (bag[(p / 4) as usize] >> (8 * (p % 4))) as u8
}

/// Instructions of the loop body for one bag: 1 LDG.128 of the bag, 4 LDG.128 of x,
/// 4 a ticket (shift, AND, LDS, FFMA) and 5 to end the round: 74.
pub fn bag_instructions() -> u32 {
    1 + BAG_WEIGHTS / 4 + 4 * BAG_WEIGHTS + 5
}

/// Bytes of tickets an m x n matrix takes: one a weight.
pub fn bytes_moved(m: u32, n: u32) -> u64 {
    m as u64 * n as u64
}

/// What the kernel computes for one row: `crate::bags::row_sum_plain` over the weights decoded
/// with `ticket` and the codebook, with the same accumulators (same order, same bits).
pub fn row_sum(row_bags: &[u32], n: u32, codebook: &[f32], x: &[f32], accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> Result<f32, Error> {
    let needed = n.div_ceil(BAG_WEIGHTS) as usize * 4;
    if row_bags.len() < needed { return Err(Error::TooFewWords { needed, given: row_bags.len() }); }
    if codebook.len() < LEVELS { return Err(Error::Codebook { needed: LEVELS, given: codebook.len() }); }
    if x.len() < n as usize { return Err(Error::TooFewValues { needed: n as usize, given: x.len() }); }
    let w: Vec<f32> = (0..n as usize).map(|j| {
        let b = j / 16 * 4;
        codebook[ticket(&[row_bags[b], row_bags[b + 1], row_bags[b + 2], row_bags[b + 3]], j as u32 % 16) as usize]
    }).collect();
    crate::bags::row_sum_plain(&w, x, accumulators, fma).map_err(|_| Error::TooFewValues { needed: n as usize, given: x.len() })
}

/// The kernel, laid out as `crate::ticketmv::build` way Booth. Registers: R0 row, R1 bag counter,
/// R2:R3 bag pointer, R4:R5 x pointer, R6:R7 y address, R8..R11 the bag, R12..R15 accumulators,
/// R16 4 * ticket (and a codebook value on its way), R17 the weight, R24..R39 the bag's x.
/// Highest R39: register count 42 (fact c). Shared memory 1024 bytes. Launch `ticketbase::grid(m, block_x)`.
pub fn build(p: &crate::ticketbase::Product, codebook: &[f32], block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp as fp;
    use crate::sm70ops::{self as ops, Cmp};
    use crate::ticketbase::{check_array, grid};
    if codebook.len() != LEVELS { return Err(Error::Codebook { needed: LEVELS, given: codebook.len() }); }
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    let n = p.n;
    let rw = row_words(n)?;
    let row_bytes = 4 * u64::from(rw);
    let bs = Error::Base;
    check_array("w", p.w, u64::from(p.m) * row_bytes, 16).map_err(bs)?;
    check_array("x", p.x, 4 * u64::from(n), 16).map_err(bs)?;
    check_array("y", p.y, 4 * u64::from(p.m), 4).map_err(bs)?;
    grid(p.m, block_x).map_err(bs)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let lo = |v: u64| v as u32;
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: Vec<(crate::sm70::Inst, String)> = Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(bs)?;
    for (v, c) in codebook.iter().enumerate() {
        let cb = c.to_bits();
        l.push((mov_imm(16, cb).map_err(e)?, format!("MOV R16, {cb:#x}")));
        l.push((nop(), "NOP".into()));
        l.push((bits::store_shared_32(None, 16, 4 * v as i32).map_err(b)?, format!("STS.32 [RZ+{:#x}], R16", 4 * v)));
    }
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
    for q in 0..BAG_WEIGHTS / 4 {
        let d = 24 + 4 * q as u8;
        l.push((bits::load_global(d, 4, 16 * q as i32, 4).map_err(b)?, format!("LDG.E.128 R{d}, [R4.64+{:#x}]", 16 * q)));
    }
    let mask = 0x3FCu32;
    for j in 0..BAG_WEIGHTS {
        let (wd, s) = (8 + (j / 4) as u8, 8 * (j % 4));
        let acc = 12 + (j % accumulators as u32) as u8;
        let xr = 24 + j as u8;
        if s == 0 {
            l.push((ops::shl_imm(16, wd, 2).map_err(o)?, format!("SHL R16, R{wd}, 2")));
        } else {
            l.push((bits::shr_imm(16, wd, (s - 2) as u8, false).map_err(b)?, format!("SHR.U32 R16, R{wd}, {}", s - 2)));
        }
        l.push((bits::lop_imm(16, 16, mask, Logic::And).map_err(b)?, format!("LOP3.AND R16, R16, {mask:#x}")));
        l.push((bits::load_shared_32(17, Some(16), 0).map_err(b)?, "LDS.32 R17, [R16]".into()));
        l.push((fp::ffma(acc, 17, xr, acc).map_err(f)?, format!("FFMA R{acc}, R17, R{xr}, R{acc}")));
    }
    let bags = n / BAG_WEIGHTS;
    l.push((ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    l.push((ops::iadd3_imm(4, 4, 4 * BAG_WEIGHTS).map_err(o)?, format!("IADD3 R4, R4, {}, RZ", 4 * BAG_WEIGHTS)));
    l.push((ops::iadd3_imm(1, 1, 1).map_err(o)?, "IADD3 R1, R1, 1, RZ".into()));
    l.push((ops::isetp_imm(0, Cmp::Lt, false, 1, bags).map_err(o)?, format!("ISETP.LT.U32 P0, R1, {bags}")));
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
    crate::ticketbase::finish(l, 24 + BAG_WEIGHTS - 1, 4 * LEVELS as u32).map_err(bs)
}
