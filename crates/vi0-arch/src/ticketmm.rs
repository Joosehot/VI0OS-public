//! C = W * X with W as bags of tickets (`crate::bags`), X and C plain 32-bit floats, one thread an
//! element of C. Each weight is looked up in the block's shared memory (way Booth of
//! `crate::ticketmv`) right before its multiply-add; nothing decoded is written to memory.
//! Fact (a): every instruction used here has run on the card and was right.
//! Fact (b): a NOP stands right before every store (global or shared).
//! Fact (c): registers = highest GPR + 1 + RESERVED_GPRS. Fact (d): serial schedule, delay 15,
//! by `crate::ticketbase::finish`. Fact (e): a wrong kernel raises no exception; the host checks C.

use alloc::{format, string::String, vec::Vec};

/// W: m rows of bags, row r at w + 4 * r * row_words(layout, k). X: k x n floats. C: m x n floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrices { pub w: u64, pub x: u64, pub c: u64, pub m: u32, pub k: u32, pub n: u32 }

/// What made the ticket matrix product impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Bags(crate::bags::Error),
    Codebook { needed: u32, given: usize },
    KNotMultiple { k: u32, bag_weights: u32 },
    OffsetTooLarge { n: u32, offset: u64 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    Shape(crate::fpkernels::Error),
    Base(crate::ticketbase::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Bags(e) => write!(f, "bag layout: {e}"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but the layout needs exactly {needed}"),
            Error::KNotMultiple { k, bag_weights } => write!(f, "k = {k} is not a multiple of {bag_weights}, the tickets in one bag"),
            Error::OffsetTooLarge { n, offset } => write!(f, "n = {n} needs a load offset of {offset} bytes, above the signed 24-bit field (at most 8388607)"),
            Error::Unaligned { name, address, align } => write!(f, "array {name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::Shape(e) => write!(f, "matrices: {e}"),
            Error::Base(e) => write!(f, "{e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// Loop body for one bag: 1 LDG.128, 5 a ticket (shift, AND, LDS, LDG.32, FFMA), 5 to end the
/// round. 4-bit 166, 2-bit 326; 0 for a layout that is not one.
pub fn bag_instructions(layout: &crate::bags::Layout) -> u32 {
    match crate::bags::bag_weights(layout) { Ok(bw) => 1 + 5 * bw + 5, Err(_) => 0 }
}

/// 2 * m * k * n, as `crate::fpmatmul::operations` counts.
pub fn operations(mx: &Matrices) -> u64 {
    2 * mx.m as u64 * mx.k as u64 * mx.n as u64
}

/// C = W * X, one thread an element: col = ctaid.x * block[0] + tid.x, row = ctaid.y * block[1] + tid.y.
/// Registers: R0 col, R1 row, R2:R3 bag pointer, R4:R5 X pointer (x[(bag * bw) * n + col]),
/// R6:R7 the C address, R8..R11 the bag, R12..R15 four accumulators (+0.0), R16 4 * ticket (and the
/// codebook value while storing it), R17 the weight, R18 the X element, R19 the bag counter,
/// R20 scratch. Highest R20: register count 23 (fact c). Shared memory: 4 * levels bytes.
/// One ticket takes 5 instructions (SHR by shift - 2 or SHL by 2, AND, LDS, LDG.32 at offset
/// 4 * n * p, FFMA into acc j mod 4); one bag `bag_instructions` (166 for 4-bit, 326 for 2-bit).
/// After the loop: (acc0 + acc1) + (acc2 + acc3) by FADD, NOP, store. This is the order of
/// `crate::fpmatmul::build` with 4 accumulators, so the host checks an element with
/// `crate::fpmatmul::element(.., 4, ..)` over the decoded weights (same bits, fact e).
pub fn build(layout: &crate::bags::Layout, mx: &Matrices, codebook: &[f32], block: [u32; 2]) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp as fp;
    use crate::sm70ops::{self as ops, Cmp};
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    if codebook.len() != lv as usize { return Err(Error::Codebook { needed: lv, given: codebook.len() }); }
    let Matrices { w, x, c, m, k, n } = *mx;
    crate::fpkernels::grid_for_matrix(m, n, block).map_err(Error::Shape)?;
    if k == 0 { return Err(Error::Shape(crate::fpkernels::Error::ZeroK)); }
    if k % bw != 0 { return Err(Error::KNotMultiple { k, bag_weights: bw }); }
    let off = 4 * n as u64 * (bw as u64 - 1);
    if off > 0x7F_FFFF { return Err(Error::OffsetTooLarge { n, offset: off }); }
    let rw = crate::bags::row_words(layout, k).map_err(Error::Bags)?;
    let rb = 4 * rw as u64;
    for (name, address, align, bytes) in [
        ("w", w, 16u64, m as u64 * rb),
        ("x", x, 4, 4 * k as u64 * n as u64),
        ("c", c, 4, 4 * m as u64 * n as u64),
    ] {
        if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: Vec<(crate::sm70::Inst, String)> = Vec::new();
    l.push((ops::s2r(0, ops::SV_CTAID_X).map_err(o)?, "S2R R0, SR_CTAID.X".into()));
    l.push((ops::s2r(20, ops::SV_TID_X).map_err(o)?, "S2R R20, SR_TID.X".into()));
    l.push((fp::imad_imm(0, 0, block[0], 20).map_err(f)?, format!("IMAD R0, R0, {}, R20", block[0])));
    l.push((ops::s2r(1, fp::SV_CTAID_Y).map_err(o)?, "S2R R1, SR_CTAID.Y".into()));
    l.push((ops::s2r(20, fp::SV_TID_Y).map_err(o)?, "S2R R20, SR_TID.Y".into()));
    l.push((fp::imad_imm(1, 1, block[1], 20).map_err(f)?, format!("IMAD R1, R1, {}, R20", block[1])));
    for (v, cv) in codebook.iter().enumerate() {
        let cb = cv.to_bits();
        l.push((mov_imm(16, cb).map_err(e)?, format!("MOV R16, {cb:#x}")));
        l.push((nop(), "NOP".into()));
        l.push((bits::store_shared_32(None, 16, 4 * v as i32).map_err(b)?, format!("STS.32 [RZ+{:#x}], R16", 4 * v)));
    }
    let rb32 = rb as u32;
    l.push((mov_imm(2, w as u32).map_err(e)?, format!("MOV R2, {:#x}", w as u32)));
    l.push((fp::imad_imm(2, 1, rb32, 2).map_err(f)?, format!("IMAD R2, R1, {rb32}, R2")));
    l.push((mov_imm(3, hi(w)).map_err(e)?, format!("MOV R3, {:#x}", hi(w))));
    l.push((mov_imm(4, x as u32).map_err(e)?, format!("MOV R4, {:#x}", x as u32)));
    l.push((fp::imad_imm(4, 0, 4, 4).map_err(f)?, "IMAD R4, R0, 4, R4".into()));
    l.push((mov_imm(5, hi(x)).map_err(e)?, format!("MOV R5, {:#x}", hi(x))));
    l.push((mov_imm(6, c as u32).map_err(e)?, format!("MOV R6, {:#x}", c as u32)));
    l.push((fp::imad_imm(20, 1, n, 0).map_err(f)?, format!("IMAD R20, R1, {n}, R0")));
    l.push((fp::imad_imm(6, 20, 4, 6).map_err(f)?, "IMAD R6, R20, 4, R6".into()));
    l.push((mov_imm(7, hi(c)).map_err(e)?, format!("MOV R7, {:#x}", hi(c))));
    for a in 0..4u8 { l.push((mov_imm(12 + a, 0).map_err(e)?, format!("MOV R{}, 0", 12 + a))); }
    l.push((mov_imm(19, 0).map_err(e)?, "MOV R19, 0".into()));
    let start = l.len();
    l.push((bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    let mask = 4 * (lv - 1);
    let tb = layout.ticket_bits as u32;
    for p in 0..bw {
        let (wd, s) = (8 + (p * tb / 32) as u8, p * tb % 32);
        if s == 0 {
            l.push((ops::shl_imm(16, wd, 2).map_err(o)?, format!("SHL R16, R{wd}, 2")));
        } else {
            l.push((bits::shr_imm(16, wd, (s - 2) as u8, false).map_err(b)?, format!("SHR.U32 R16, R{wd}, {}", s - 2)));
        }
        l.push((bits::lop_imm(16, 16, mask, Logic::And).map_err(b)?, format!("LOP3.AND R16, R16, {mask:#x}")));
        l.push((bits::load_shared_32(17, Some(16), 0).map_err(b)?, "LDS.32 R17, [R16]".into()));
        let xo = 4 * n * p;
        l.push((ops::load_global_32(18, 4, xo as i32).map_err(o)?, format!("LDG.E.32 R18, [R4.64+{xo:#x}]")));
        let acc = 12 + (p % 4) as u8;
        l.push((fp::ffma(acc, 17, 18, acc).map_err(f)?, format!("FFMA R{acc}, R17, R18, R{acc}")));
    }
    let xs = n.wrapping_mul(4).wrapping_mul(bw);
    l.push((ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    l.push((ops::iadd3_imm(4, 4, xs).map_err(o)?, format!("IADD3 R4, R4, {xs}, RZ")));
    l.push((ops::iadd3_imm(19, 19, 1).map_err(o)?, "IADD3 R19, R19, 1, RZ".into()));
    let bags = k / bw;
    l.push((ops::isetp_imm(0, Cmp::Lt, false, 19, bags).map_err(o)?, format!("ISETP.LT.U32 P0, R19, {bags}")));
    let back = -(((l.len() + 1 - start) * 16) as i32);
    l.push((ops::bra(back, Some((0, false))).map_err(o)?, format!("@P0 BRA {:#06x}", start * 16)));
    for (d, s) in [(12u8, 13u8), (14, 15), (12, 14)] {
        l.push((fp::fadd(d, d, s).map_err(f)?, format!("FADD R{d}, R{d}, R{s}")));
    }
    l.push((nop(), "NOP".into()));
    l.push((store_global_32(6, 12, 0).map_err(e)?, "STG.E.32 [R6.64], R12".into()));
    l.push((exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 20, 4 * lv).map_err(Error::Base)
}
