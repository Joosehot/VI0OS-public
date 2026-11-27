//! What every ticket kernel shares, the data kernels, and the plain product to beat.
//! Fact (b): a NOP stands right before every store (global or shared). Fact (c): the register
//! count is the highest GPR used + 1 + `crate::sm70::RESERVED_GPRS`. Fact (d): every kernel is
//! scheduled by `crate::sm70sched::serial` with every delay set to 15. Fact (e): every thread
//! stores at a word of its own, and the host can repeat each kernel's result.

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::sm70::{self, Inst};
use crate::sm70fp as fp;
use crate::sm70ops as ops;
use crate::sm70sched::{self as sched, Kind};

/// A kernel and the shared memory a thread block needs (0 if none).
#[derive(Clone, Debug, PartialEq)]
pub struct Built { pub kernel: crate::kernels::Kernel, pub shared_bytes: u32 }

/// y = W * x: W is m x n (bags or plain floats), x has n floats, y has m.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Product { pub w: u64, pub x: u64, pub y: u64, pub m: u32, pub n: u32 }

/// The word at index i is i * mul + add, wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordRule { pub mul: u32, pub add: u32 }

/// What made a kernel or a launch shape impossible.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Empty,
    BlockX { block_x: u32 },
    NotMultiple { count: u32, block_x: u32 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    Columns { n: u32, multiple: u32 },
    Accumulators { accumulators: u8 },
    Codebook { needed: usize, given: usize },
    UnknownOpcode { opcode: u32 },
    Bags(crate::bags::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
    Sched(crate::sm70sched::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Empty => write!(f, "count is 0: at least one thread is needed"),
            Error::BlockX { block_x } => write!(f, "block size {block_x} is not 1 to 1024"),
            Error::NotMultiple { count, block_x } => write!(f, "count {count} is not a multiple of block size {block_x}"),
            Error::Unaligned { name, address, align } => write!(f, "array {name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::Columns { n, multiple } => write!(f, "n = {n} is not a positive multiple of {multiple}"),
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: only 1, 2 or 4"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but {needed} are needed"),
            Error::UnknownOpcode { opcode } => write!(f, "opcode {opcode:#05x} has no known scheduling kind"),
            Error::Bags(e) => write!(f, "bags: {e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
        }
    }
}

/// Fact (d): the delay every instruction gets.
pub const SERIAL_DELAY: u8 = 15;

/// The address must be a multiple of `align`; its low half plus `bytes` must not pass 32 bits.
pub fn check_array(name: &'static str, address: u64, bytes: u64, align: u64) -> Result<(), Error> {
    if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
    if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    Ok(())
}

/// Grid [m / block_x, 1, 1] and block [block_x, 1, 1]: one thread a row.
pub fn grid(m: u32, block_x: u32) -> Result<([u32; 3], [u32; 3]), Error> {
    if m == 0 { return Err(Error::Empty); }
    if block_x == 0 || block_x > 1024 { return Err(Error::BlockX { block_x }); }
    if m % block_x != 0 { return Err(Error::NotMultiple { count: m, block_x }); }
    Ok(([m / block_x, 1, 1], [block_x, 1, 1]))
}

/// Kinds (sm70bits::class first, then sm70fp::kind_of), serial schedule with delay 15 (fact d),
/// register count of fact (c), listing "{:04x}: text".
pub fn finish(lines: Vec<(Inst, String)>, highest_gpr: u32, shared_bytes: u32) -> Result<Built, Error> {
    use crate::sm70bits::Class;
    let kinds = lines.iter().map(|(i, _)| match crate::sm70bits::class(i) {
        Some(Class::Load) => Ok(Kind::Load),
        Some(Class::Store) => Ok(Kind::Store),
        Some(_) => Ok(Kind::Fixed),
        None => fp::kind_of(i).ok_or(Error::UnknownOpcode { opcode: i[0] & 0xFFF }),
    }).collect::<Result<Vec<Kind>, Error>>()?;
    let mut words = Vec::new();
    let mut listing = Vec::new();
    for (n, ((mut inst, text), mut d)) in lines.into_iter().zip(sched::serial(&kinds)).enumerate() {
        d.delay = SERIAL_DELAY;
        sched::apply(&mut inst, &d).map_err(Error::Sched)?;
        words.extend_from_slice(&inst);
        listing.push(format!("{:04x}: {}", n * 16, text));
    }
    let registers = highest_gpr + 1 + sm70::RESERVED_GPRS;
    Ok(Built { kernel: crate::kernels::Kernel { words, registers, listing }, shared_bytes })
}

/// S2R dst = ctaid.x; S2R scratch = tid.x; IMAD dst = dst * block_x + scratch.
pub fn row_index(lines: &mut Vec<(Inst, String)>, dst: u8, scratch: u8, block_x: u32) -> Result<(), Error> {
    if block_x == 0 || block_x > 1024 { return Err(Error::BlockX { block_x }); }
    lines.push((ops::s2r(dst, ops::SV_CTAID_X).map_err(Error::Ops)?, format!("S2R R{dst}, SR_CTAID.X")));
    lines.push((ops::s2r(scratch, ops::SV_TID_X).map_err(Error::Ops)?, format!("S2R R{scratch}, SR_TID.X")));
    lines.push((fp::imad_imm(dst, dst, block_x, scratch).map_err(Error::Fp)?, format!("IMAD R{dst}, R{dst}, {block_x}, R{scratch}")));
    Ok(())
}

/// The word at `index`: (index mod 2^32) * mul + add, wrapping.
pub fn word(rule: &WordRule, index: u64) -> u32 {
    (index as u32).wrapping_mul(rule.mul).wrapping_add(rule.add)
}

/// Thread i of `count` stores word(rule, first_index + i) at base + 4 * i.
/// Registers: R0 i, R1 tid, R2:R3 the address, R4 the word; count 7. Straight code, no loop.
pub fn fill_words(base: u64, first_index: u32, count: u32, rule: &WordRule, block_x: u32) -> Result<Built, Error> {
    grid(count, block_x)?;
    check_array("base", base, 4 * count as u64, 4)?;
    let (e, p) = (Error::Encode, Error::Fp);
    let start = word(rule, first_index as u64);
    let (lo, hi) = (base as u32, (base >> 32) as u32);
    let mut l: Vec<(Inst, String)> = Vec::new();
    row_index(&mut l, 0, 1, block_x)?;
    l.push((sm70::mov_imm(4, start).map_err(e)?, format!("MOV R4, {start:#x}")));
    l.push((fp::imad_imm(4, 0, rule.mul, 4).map_err(p)?, format!("IMAD R4, R0, {:#x}, R4", rule.mul)));
    l.push((sm70::mov_imm(2, lo).map_err(e)?, format!("MOV R2, {lo:#x}")));
    l.push((sm70::mov_imm(3, hi).map_err(e)?, format!("MOV R3, {hi:#x}")));
    l.push((fp::imad_imm(2, 0, 4, 2).map_err(p)?, "IMAD R2, R0, 4, R2".into()));
    l.push((sm70::nop(), "NOP".into()));
    l.push((sm70::store_global_32(2, 4, 0).map_err(e)?, "STG.E.32 [R2.64], R4".into()));
    l.push((sm70::exit(), "EXIT".into()));
    finish(l, 4, 0)
}

/// Writes the plain f32 weights the bags stand for: thread b loads bag b with one 128-bit
/// load and, for every ticket p in order, stores codebook[ticket] at out + 4 * (b * bag_weights + p).
/// The lookup is way 4a: the thread first stores the whole codebook into its block's shared
/// memory (value v at offset 4 * v; every thread stores the same values, which is harmless),
/// then each ticket becomes 4 * ticket by SHR (shift - 2) and AND ((levels - 1) << 2), or by
/// SHL 2 for the ticket at shift 0 of a word, and is loaded by LDS from that offset.
/// Straight code, no loop. Registers: R0 b, R1 scratch, R2:R3 the bag's address, R4..R7 the bag,
/// R8:R9 the output address, R10 a codebook value, R11 4 * ticket, R12 the value: count 15.
/// Fact (b): a NOP before every store (shared and global). Fact (d): serial schedule, delay 15.
/// Fact (a): SHR, AND, LDS, STS and the 128-bit load have not been run on the card yet.
/// One ticket takes 5 instructions (shift, AND, LDS, NOP, STG). Launch `grid(bag_count, block_x)`.
pub fn decode_bags(layout: &crate::bags::Layout, bags: u64, out: u64, bag_count: u32, codebook: &[f32], block_x: u32) -> Result<Built, Error> {
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    if codebook.len() != lv as usize {
        return Err(Error::Codebook { needed: lv as usize, given: codebook.len() });
    }
    grid(bag_count, block_x)?;
    check_array("bags", bags, 16 * u64::from(bag_count), 16)?;
    check_array("out", out, 4 * u64::from(bw) * u64::from(bag_count), 4)?;
    let (e, o, f, bt) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    row_index(&mut l, 0, 1, block_x)?;
    l.push((crate::sm70::mov_imm(2, bags as u32).map_err(e)?, alloc::format!("MOV R2, {:#x}", bags as u32)));
    l.push((crate::sm70fp::imad_imm(2, 0, 16, 2).map_err(f)?, "IMAD R2, R0, 16, R2".into()));
    l.push((crate::sm70::mov_imm(3, (bags >> 32) as u32).map_err(e)?, alloc::format!("MOV R3, {:#x}", bags >> 32)));
    l.push((crate::sm70bits::load_global(4, 2, 0, 4).map_err(bt)?, "LDG.E.128 R4, [R2.64]".into()));
    let ob = 4 * bw;
    l.push((crate::sm70::mov_imm(8, out as u32).map_err(e)?, alloc::format!("MOV R8, {:#x}", out as u32)));
    l.push((crate::sm70fp::imad_imm(8, 0, ob, 8).map_err(f)?, alloc::format!("IMAD R8, R0, {ob}, R8")));
    l.push((crate::sm70::mov_imm(9, (out >> 32) as u32).map_err(e)?, alloc::format!("MOV R9, {:#x}", out >> 32)));
    for (v, c) in codebook.iter().enumerate() {
        let b = c.to_bits();
        l.push((crate::sm70::mov_imm(10, b).map_err(e)?, alloc::format!("MOV R10, {b:#x}")));
        l.push((crate::sm70::nop(), "NOP".into()));
        l.push((crate::sm70bits::store_shared_32(None, 10, 4 * v as i32).map_err(bt)?, alloc::format!("STS.32 [RZ+{:#x}], R10", 4 * v)));
    }
    let mask = (lv - 1) << 2;
    for p in 0..bw {
        let (w, s) = crate::bags::place(layout, p).map_err(Error::Bags)?;
        let r = 4 + w as u8;
        if s == 0 {
            l.push((crate::sm70ops::shl_imm(11, r, 2).map_err(o)?, alloc::format!("SHL R11, R{r}, 2")));
        } else {
            let sh = (s - 2) as u8;
            l.push((crate::sm70bits::shr_imm(11, r, sh, false).map_err(bt)?, alloc::format!("SHR.U32 R11, R{r}, {sh}")));
        }
        l.push((crate::sm70bits::lop_imm(11, 11, mask, crate::sm70bits::Logic::And).map_err(bt)?, alloc::format!("LOP3.AND R11, R11, {mask:#x}")));
        l.push((crate::sm70bits::load_shared_32(12, Some(11), 0).map_err(bt)?, "LDS.32 R12, [R11]".into()));
        l.push((crate::sm70::nop(), "NOP".into()));
        l.push((crate::sm70::store_global_32(8, 12, 4 * p as i32).map_err(e)?, alloc::format!("STG.E.32 [R8.64+{:#x}], R12", 4 * p)));
    }
    l.push((crate::sm70::exit(), "EXIT".into()));
    finish(l, 12, 4 * lv)
}

/// y[row] = sum over j of w[row * n + j] * x[j], W plain 32-bit floats row by row.
/// Registers: R0 row (R1 scratch), R2:R3 &w[row*n + 4r], R4:R5 &x[4r], R6 round counter,
/// R8..R11 four weights, R12..R15 four elements of x (one 128-bit load each), R16..R19 the
/// accumulators (product j into R16 + j mod accumulators, all +0.0), R20:R21 &y[row].
/// The loop takes 11 instructions for 4 weights: 2 LDG.128, 2 IADD3, 4 FFMA, IADD3, ISETP, BRA
/// (back -176 bytes, counted from after the BRA). Final sums as `crate::bags::row_sum_plain`:
/// acc0; acc0 + acc1; (acc0 + acc1) + (acc2 + acc3). Fact (a): the 128-bit load is not yet run
/// on the card. Fact (b): a NOP before the store. Fact (c): highest R21, count 24.
/// Fact (e): check every y[row] with `crate::bags::row_sum_plain` and a fused multiply-add.
pub fn plain(p: &Product, block_x: u32, accumulators: u8) -> Result<Built, Error> {
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    if p.n == 0 || p.n % 32 != 0 { return Err(Error::Columns { n: p.n, multiple: 32 }); }
    grid(p.m, block_x)?;
    check_array("w", p.w, 4 * p.m as u64 * p.n as u64, 16)?;
    check_array("x", p.x, 4 * p.n as u64, 16)?;
    check_array("y", p.y, 4 * p.m as u64, 4)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let hi = |v: u64| (v >> 32) as u32;
    let n4 = p.n.wrapping_mul(4);
    let rounds = p.n / 4;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    row_index(&mut l, 0, 1, block_x)?;
    l.push((crate::sm70::mov_imm(2, p.w as u32).map_err(e)?, alloc::format!("MOV R2, {:#x}", p.w as u32)));
    l.push((crate::sm70fp::imad_imm(2, 0, n4, 2).map_err(f)?, alloc::format!("IMAD R2, R0, {n4}, R2")));
    l.push((crate::sm70::mov_imm(3, hi(p.w)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(p.w))));
    l.push((crate::sm70::mov_imm(4, p.x as u32).map_err(e)?, alloc::format!("MOV R4, {:#x}", p.x as u32)));
    l.push((crate::sm70::mov_imm(5, hi(p.x)).map_err(e)?, alloc::format!("MOV R5, {:#x}", hi(p.x))));
    l.push((crate::sm70::mov_imm(6, 0).map_err(e)?, "MOV R6, 0".into()));
    for a in 0..accumulators {
        l.push((crate::sm70::mov_imm(16 + a, 0).map_err(e)?, alloc::format!("MOV R{}, 0", 16 + a)));
    }
    l.push((crate::sm70bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    l.push((crate::sm70bits::load_global(12, 4, 0, 4).map_err(b)?, "LDG.E.128 R12, [R4.64]".into()));
    l.push((crate::sm70ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    l.push((crate::sm70ops::iadd3_imm(4, 4, 16).map_err(o)?, "IADD3 R4, R4, 16, RZ".into()));
    for j in 0..4u8 {
        let acc = 16 + j % accumulators;
        l.push((crate::sm70fp::ffma(acc, 8 + j, 12 + j, acc).map_err(f)?,
            alloc::format!("FFMA R{acc}, R{}, R{}, R{acc}", 8 + j, 12 + j)));
    }
    l.push((crate::sm70ops::iadd3_imm(6, 6, 1).map_err(o)?, "IADD3 R6, R6, 1, RZ".into()));
    l.push((crate::sm70ops::isetp_imm(0, crate::sm70ops::Cmp::Lt, false, 6, rounds).map_err(o)?,
        alloc::format!("ISETP.LT.U32 P0, R6, {rounds}")));
    l.push((crate::sm70ops::bra(-176, Some((0, false))).map_err(o)?, "@P0 BRA -176".into()));
    let add = |d: u8, a: u8, c: u8, l: &mut alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)>| -> Result<(), Error> {
        l.push((crate::sm70fp::fadd(d, a, c).map_err(Error::Fp)?, alloc::format!("FADD R{d}, R{a}, R{c}")));
        Ok(())
    };
    if accumulators >= 2 { add(16, 16, 17, &mut l)?; }
    if accumulators == 4 { add(18, 18, 19, &mut l)?; add(16, 16, 18, &mut l)?; }
    l.push((crate::sm70::mov_imm(20, p.y as u32).map_err(e)?, alloc::format!("MOV R20, {:#x}", p.y as u32)));
    l.push((crate::sm70fp::imad_imm(20, 0, 4, 20).map_err(f)?, "IMAD R20, R0, 4, R20".into()));
    l.push((crate::sm70::mov_imm(21, hi(p.y)).map_err(e)?, alloc::format!("MOV R21, {:#x}", hi(p.y))));
    l.push((crate::sm70::nop(), "NOP".into()));
    l.push((crate::sm70::store_global_32(20, 16, 0).map_err(e)?, "STG.E.32 [R20.64], R16".into()));
    l.push((crate::sm70::exit(), "EXIT".into()));
    finish(l, 21, 0)
}
