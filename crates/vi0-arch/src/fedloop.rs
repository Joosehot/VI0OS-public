//! The gladiators on top of the multiply-add loop (`crate::fmaloop`, 4 chains: the best kernel
//! of bench_stable's run 36, 16.49 teraflops): the weights travel from the card's memory as
//! tickets in 128-bit bags, are opened ONCE a tile into registers, and the loop then runs on
//! real 32-bit floats with nothing but multiply-adds, a counter, a compare and a branch.
//!
//! In `crate::fmaloop`'s ticket kernel every multiply-add opened its own ticket (a shift, an
//! AND and a shared-memory load before each): 67 instructions a round for 16 multiply-adds,
//! 4.01 teraflops on the card. Here a tile is one bag: 64 weights with 2-bit tickets, 32 with
//! 4-bit, 16 with 8-bit. A thread
//!   1. loads the bag with one 128-bit load (thread i takes bag (i + tile) mod `span`, so the
//!      threads' bags differ and move on every tile);
//!   2. opens every ticket once: brings it to "4 * ticket" (a shift and an AND) and loads its
//!      value from the codebook in its block's shared memory, each weight into a register of
//!      its own;
//!   3. with `prefetch`, asks for the next tile's bag right away (double buffering: the bag
//!      registers are free once the tickets are opened, and the load travels while the tile
//!      computes; NAK's scheduling makes every branch wait for open loads, so the overlap is
//!      the first round of the tile);
//!   4. runs `rounds` rounds of the loop: one multiply-add for each weight of the tile, weight
//!      p into chain p mod 4, the multiplier the weight's register.
//! So a weight is opened once and used `rounds` times; the cost of opening is 3 instructions a
//! weight a tile against `rounds` multiply-adds.
//!
//! Layout of a bag (`crate::bags`' for 2 and 4 bits, the same rule for 8): ticket p lies at
//! bits p * bits of the 128, counted from the lowest bit of word 0. One ticket is one weight;
//! the codebook has 2^bits values of 32 bits and is one for the whole kernel.
//!
//! Facts of the card kept: a NOP right before every store; register count = highest register
//! + 1 + `sm70::RESERVED_GPRS`; NAK's real scheduling (`sm70timed`).

use alloc::{format, string::String, vec::Vec};
use core::fmt;

use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};

/// The first register of the tile's weights.
// A multiple of 4: on the card (run 49) a 128-bit load into registers that did not start at a
// multiple of 4 raised "Misaligned Register" (the byte table loads four weights at once).
pub const FIRST_WEIGHT: u8 = 32;

/// How the kernel is shaped.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// Where the threads store: thread i stores at `out + 4 * i`.
    pub out: u64,
    /// The bags: `span` of them, 16 bytes each.
    pub bags: u64,
    /// Bags the threads go around in: a power of two.
    pub span: u32,
    /// Blocks in x and y, and the threads of a block in x and y.
    pub grid: [u32; 2],
    pub block: [u32; 2],
    /// Bits a ticket: 2, 4 or 8.
    pub bits: u8,
    /// The codebook: 2^bits values.
    pub codebook: Vec<f32>,
    /// Tiles a thread computes, at least 1.
    pub tiles: u32,
    /// Rounds of the loop a tile, at least 1: how many times each weight is used.
    pub rounds: u32,
    /// The addend of every multiply-add.
    pub add: f32,
    /// Ask for the next tile's bag before the tile computes.
    pub prefetch: bool,
    /// FOR FINDING WHAT COSTS: with `Some`, no bag is loaded from memory: every tile's bag is
    /// these four words, set by MOVs (the same number of instructions as the load's address and
    /// load). `expected` must then be given a `bag` that returns these words.
    pub fixed_bag: Option<[u32; 4]>,
    /// FOR FINDING WHAT COSTS: false = no ticket is opened: each weight's register is set by one
    /// MOV to the value its ticket stands for (needs `fixed_bag`). True is the real kernel.
    pub lookup: bool,
    /// THE BYTE TABLE (2-bit tickets, blocks of exactly 256 threads): four tickets are opened by
    /// ONE lookup. A byte of the bag holds four tickets; the block first builds, once, a table of
    /// 256 entries of four floats in its shared memory (thread t of the block writes entry t: the
    /// codebook's values for the four tickets of the byte t), then all pass a barrier. Opening a
    /// tile is then, for each byte of the bag, a shift, an AND and one 128-bit shared load that
    /// fills four weight registers: 3 instructions for 4 weights instead of 3 for each. The
    /// codebook is written once a thread (4 values), the table once a block.
    pub byte_table: bool,
    /// STAGE TIMING (`crate::stagetime`): with `Some(address)` every thread counts the cycles it
    /// spends in each of `STAGES`, and thread 0 of each block stores the four sums at
    /// `address + 16 * block`. Same result; 5 instructions more at the end of each stage.
    pub timed: Option<u64>,
    /// FEWER REGISTERS: the bag's weights are opened and used `group` at a time (16, 32 or 64; 0
    /// = all of the bag's weights at once, as before). Only `group` weight registers are needed:
    /// with 16 the kernel needs about 50 registers instead of about 98, so more warps fit an SM.
    /// The bag is still loaded once; each group is opened once and then used `rounds` times.
    pub group: u32,
    /// THE NIBBLE TABLE (2-bit tickets): two tickets opened by one 64-bit shared lookup, in a table
    /// of 16 entries of two floats (128 bytes) that every thread writes itself (the same values,
    /// so no barrier). Its 16 entries lie in 16 different pairs of banks, so a warp's lookup has no
    /// bank conflict whatever tickets its threads hold (the byte table of run 50 has 256 entries
    /// of 16 bytes over 32 banks, and its lookups did conflict: inferred, not measured).
    pub nibble: bool,
}

/// The stages of the timing, in the order their sums are stored.
pub const STAGES: [&str; 4] = [
    "setup (the thread's number, the codebook, the table and its barrier)",
    "FEEDING: the bag asked from memory and its tickets opened into registers",
    "the multiply-adds on registers (the 4-chain loop)",
    "the result summed and stored",
];

/// What made the kernel impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Bits { bits: u8 },
    Codebook { have: usize, need: usize },
    Count,
    NoLookupNeedsFixedBag,
    ByteTable { bits: u8, block: u64 },
    Group { group: u32, weights: u32 },
    Nibble { bits: u8 },
    Span { span: u32 },
    Layout { grid: [u32; 2], block: [u32; 2] },
    Address { what: &'static str, at: u64 },
    Encode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Bits { bits } => write!(f, "{bits} bits a ticket: it must be 2, 4 or 8"),
            Error::Codebook { have, need } => write!(f, "the codebook has {have} values, the tickets need {need}"),
            Error::Count => write!(f, "tiles and rounds must be at least 1"),
            Error::Group { group, weights } => write!(f, "groups of {group} weights: a group must be 0 (all) or a multiple of 4 that divides the bag's {weights} weights"),
            Error::Nibble { bits } => write!(f, "the nibble table needs 2-bit tickets that are opened, without the byte table (asked: {bits} bits)"),
            Error::ByteTable { bits, block } => write!(f, "the byte table needs 2-bit tickets and blocks of exactly 256 threads (asked: {bits} bits, {block} threads), and tickets that are opened"),
            Error::NoLookupNeedsFixedBag => write!(f, "weights can be set without opening tickets only when the bag is fixed"),
            Error::Span { span } => write!(f, "{span} bags to go around in: it must be a power of two"),
            Error::Layout { grid, block } => write!(f, "a grid of {} x {} blocks of {} x {} threads cannot be launched: every size must be at least 1, a block at most 1024 threads, and the threads in all at most 2^30", grid[0], grid[1], block[0], block[1]),
            Error::Address { what, at } => write!(f, "{what} at {at:#x} is not aligned or passes a 4 GiB boundary"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// Weights of a tile (tickets of a bag).
pub fn weights(bits: u8) -> u32 {
    128 / bits.max(1) as u32
}

/// Threads the shape launches.
pub fn threads(shape: &Shape) -> u64 {
    shape.grid[0] as u64 * shape.grid[1] as u64 * shape.block[0] as u64 * shape.block[1] as u64
}

/// Multiply-adds of one thread.
pub fn multiply_adds(shape: &Shape) -> u64 {
    shape.tiles as u64 * shape.rounds as u64 * weights(shape.bits) as u64
}

/// Floating-point operations of one launch: two for each multiply-add.
pub fn operations(shape: &Shape) -> u64 {
    threads(shape) * multiply_adds(shape) * 2
}

/// Bytes of tickets one launch loads from the card's memory (the bag asked for ahead of the
/// last tile is not counted).
pub fn bytes_loaded(shape: &Shape) -> u64 {
    threads(shape) * shape.tiles as u64 * 16
}

/// Ticket `p` of a bag.
pub fn ticket(bits: u8, bag: &[u32; 4], p: u32) -> u32 {
    let at = p * bits as u32;
    bag[(at / 32) as usize] >> (at % 32) & ((1 << bits) - 1)
}

/// The bag thread `thread` opens for tile `tile`.
pub fn bag_index(shape: &Shape, thread: u64, tile: u32) -> u32 {
    (thread as u32).wrapping_add(tile) & (shape.span - 1)
}

/// The word thread `thread` must store, in the kernel's own order of operations: the four
/// chains start at 1.0; for each tile, `rounds` times, weight p of the tile's bag goes into
/// chain p mod 4; the chains are summed as (acc0 + acc1) + (acc2 + acc3). `bag` gives the
/// four words of a bag by its index; the fused multiply-add is the caller's (core has none).
pub fn expected(shape: &Shape, thread: u64, bag: &dyn Fn(u32) -> [u32; 4], fma: &dyn Fn(f32, f32, f32) -> f32) -> u32 {
    let w = weights(shape.bits);
    let g = group_of(shape);
    let mut acc = [1.0f32; 4];
    for tile in 0..shape.tiles {
        let words = bag(bag_index(shape, thread, tile));
        let values: Vec<f32> = (0..w).map(|p| shape.codebook[ticket(shape.bits, &words, p) as usize]).collect();
        // Group by group: each group's weights `rounds` times, weight p of the bag into chain p mod 4.
        for g0 in (0..w as usize).step_by(g as usize) {
            for _ in 0..shape.rounds {
                for p in g0..g0 + g as usize {
                    acc[p % 4] = fma(acc[p % 4], values[p], shape.add);
                }
            }
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])).to_bits()
}

/// Weights opened and used at a time: `group`, or all the bag's weights when it is 0.
pub fn group_of(shape: &Shape) -> u32 {
    if shape.group == 0 { weights(shape.bits) } else { shape.group }
}

/// What `build` gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
    /// Block barriers the kernel uses: 1 with the byte table, else 0.
    pub barriers: u8,
    /// Instructions that open one tile (the load, the pointer and the tickets), and of one round.
    pub open_instructions: u32,
    pub round_instructions: u32,
}

/// The kernel. Registers: R0 the round counter; R1 the tile counter; R2:R3 the store address;
/// R4:R5 the bag's address; R6, R16, R17, R18 the chains; R8 the addend; R9 the thread's
/// number; R10..R13 its working out (R10 ends as 4 * the number); R14 the bag's index;
/// R20..R23 the bag; R26 a codebook value on its way to shared memory; R30.. the tile's weights.
pub fn build(shape: &Shape) -> Result<Built, Error> {
    let enc = |e: sm70::Error| Error::Encode(format!("{e}"));
    let ops = |e: sm70ops::Error| Error::Encode(format!("{e}"));
    let fp = |e: sm70fp::Error| Error::Encode(format!("{e}"));
    let bit = |e: sm70bits::Error| Error::Encode(format!("{e}"));
    if !matches!(shape.bits, 2 | 4 | 8) {
        return Err(Error::Bits { bits: shape.bits });
    }
    let levels = 1usize << shape.bits;
    if shape.codebook.len() != levels {
        return Err(Error::Codebook { have: shape.codebook.len(), need: levels });
    }
    if shape.tiles == 0 || shape.rounds == 0 {
        return Err(Error::Count);
    }
    if !shape.lookup && shape.fixed_bag.is_none() {
        return Err(Error::NoLookupNeedsFixedBag);
    }
    if shape.span == 0 || !shape.span.is_power_of_two() || shape.span > 1 << 27 {
        return Err(Error::Span { span: shape.span });
    }
    let (g, b) = (shape.grid, shape.block);
    let per_block = b[0] as u64 * b[1] as u64;
    if g[0] == 0 || g[1] == 0 || b[0] == 0 || b[1] == 0 || per_block > 1024 || threads(shape) > 1 << 30 {
        return Err(Error::Layout { grid: g, block: b });
    }
    if shape.out % 4 != 0 || (shape.out & 0xFFFF_FFFF) + 4 * threads(shape) > 1 << 32 {
        return Err(Error::Address { what: "the result", at: shape.out });
    }
    if shape.bags % 16 != 0 || (shape.bags & 0xFFFF_FFFF) + 16 * shape.span as u64 > 1 << 32 {
        return Err(Error::Address { what: "the bags", at: shape.bags });
    }
    if shape.timed.is_some() && !per_block.is_power_of_two() {
        return Err(Error::Layout { grid: g, block: b });
    }
    {
        let (g, w) = (shape.group, weights(shape.bits));
        if g != 0 && (g % 4 != 0 || w % g != 0) {
            return Err(Error::Group { group: g, weights: w });
        }
    }
    if shape.nibble && (shape.bits != 2 || !shape.lookup || shape.byte_table) {
        return Err(Error::Nibble { bits: shape.bits });
    }
    if shape.byte_table && (shape.bits != 2 || per_block != 256 || !shape.lookup) {
        return Err(Error::ByteTable { bits: shape.bits, block: per_block });
    }
    let w = weights(shape.bits);
    let acc = |c: u32| if c == 0 { 6u8 } else { 15 + c as u8 };
    let mask = (levels as u32 - 1) << 2;
    let mut l: Vec<Inst> = Vec::new();
    // The thread's number: ((block y * grid x + block x) * threads a block) + thread y * block x + thread x.
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(ops)?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(ops)?);
    l.push(sm70fp::imad_imm(10, 11, g[0], 10).map_err(fp)?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(ops)?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(ops)?);
    l.push(sm70fp::imad_imm(11, 13, b[0], 11).map_err(fp)?);
    l.push(sm70fp::imad_imm(10, 10, per_block as u32, 11).map_err(fp)?);
    l.push(sm70ops::iadd3_imm(9, 10, 0).map_err(ops)?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(ops)?);
    l.push(sm70::mov_imm(8, shape.add.to_bits()).map_err(enc)?);
    for c in 0..4 {
        l.push(sm70::mov_imm(acc(c), 1.0f32.to_bits()).map_err(enc)?);
    }
    // The timing's registers stand above the weights.
    let gw = group_of(shape);
    let top = FIRST_WEIGHT as u32 + gw - 1;
    let stage = |k: u32| (top + 1 + k) as u8;
    let clock = crate::stagetime::Regs { now: (top + 5) as u8, tmp: (top + 6) as u8, minus_last: (top + 7) as u8 };
    let timed = shape.timed.is_some();
    let end = |l: &mut Vec<Inst>, k: u32| -> Result<(), Error> {
        if timed {
            crate::stagetime::end(l, clock, stage(k)).map_err(bit)?;
        }
        Ok(())
    };
    if timed {
        // The block's number, kept for the sums' address: (R10 - R11) is block * threads a block.
        for k in 0..4 {
            l.push(sm70::mov_imm(stage(k), 0).map_err(enc)?);
        }
        crate::stagetime::start(&mut l, clock).map_err(bit)?;
    }
    for (v, value) in shape.codebook.iter().enumerate() {
        l.push(sm70::mov_imm(26, value.to_bits()).map_err(enc)?);
        l.push(sm70::nop());
        l.push(sm70bits::store_shared_32(None, 26, 4 * v as i32).map_err(bit)?);
    }
    if shape.byte_table {
        // Entry t of the table (t = the thread's index in its block, in R11): the codebook's values of
        // the four tickets of the byte t, looked up in the codebook this thread has just stored.
        for j in 0..4u8 {
            if j == 0 {
                l.push(sm70bits::lop_imm(24, 11, 3, Logic::And).map_err(bit)?);
            } else {
                l.push(sm70bits::shr_imm(24, 11, 2 * j, false).map_err(bit)?);
                l.push(sm70bits::lop_imm(24, 24, 3, Logic::And).map_err(bit)?);
            }
            l.push(sm70ops::shl_imm(24, 24, 2).map_err(ops)?);
            l.push(sm70bits::load_shared_32(26 + j, Some(24), 0).map_err(bit)?);
        }
        l.push(sm70ops::shl_imm(25, 11, 4).map_err(ops)?);
        for j in 0..4u8 {
            l.push(sm70::nop());
            l.push(sm70bits::store_shared_32(Some(25), 26 + j, 16 + 4 * j as i32).map_err(bit)?);
        }
        l.push(crate::sm70sync::bar());
    }
    if shape.nibble {
        // Entry e at 128 + 8 e: the values of ticket e mod 4 and ticket e / 4 (the nibble's low and high pair).
        for e in 0..16usize {
            for (half, v) in [shape.codebook[e & 3], shape.codebook[e >> 2]].iter().enumerate() {
                l.push(sm70::mov_imm(26, v.to_bits()).map_err(enc)?);
                l.push(sm70::nop());
                l.push(sm70bits::store_shared_32(None, 26, (128 + 8 * e + 4 * half) as i32).map_err(bit)?);
            }
        }
    }
    l.push(sm70::mov_imm(5, (shape.bags >> 32) as u32).map_err(enc)?);
    l.push(sm70::mov_imm(1, 0).map_err(enc)?);
    // The load of the bag of the tile whose number is in `index` (R9 itself for tile 0, else R14 = R9 + R1).
    let load = |l: &mut Vec<Inst>, index: u8| -> Result<(), Error> {
        if let Some(words) = shape.fixed_bag {
            for (w, word) in words.iter().enumerate() {
                l.push(sm70::mov_imm(20 + w as u8, *word).map_err(enc)?);
            }
            return Ok(());
        }
        l.push(sm70bits::lop_imm(14, index, shape.span - 1, Logic::And).map_err(bit)?);
        l.push(sm70ops::shl_imm(14, 14, 4).map_err(ops)?);
        l.push(sm70ops::iadd3_imm(4, 14, shape.bags as u32).map_err(ops)?);
        l.push(sm70bits::load_global(20, 4, 0, 4).map_err(bit)?);
        Ok(())
    };
    end(&mut l, 0)?;
    if shape.prefetch {
        load(&mut l, 9)?;
    }
    let tile_top = l.len();
    if !shape.prefetch {
        l.push(sm70ops::iadd3(14, 9, 1).map_err(ops)?);
        load(&mut l, 14)?;
    }
    let groups = w / gw;
    let mut round_instructions = 0u32;
    for gi in 0..groups {
        let g0 = gi * gw;
        if shape.byte_table {
            // Four tickets a lookup: byte bb of the bag, times 16, is its entry's place in the table (after the 16 bytes of the codebook).
            for bb in g0 / 4..(g0 + gw) / 4 {
                let (word, shift, r) = (20 + (bb / 4) as u8, 8 * (bb % 4), FIRST_WEIGHT + 4 * (bb - g0 / 4) as u8);
                if shift == 0 {
                    l.push(sm70ops::shl_imm(r, word, 4).map_err(ops)?);
                } else {
                    l.push(sm70bits::shr_imm(r, word, (shift - 4) as u8, false).map_err(bit)?);
                }
                l.push(sm70bits::lop_imm(r, r, 0xFF0, Logic::And).map_err(bit)?);
                l.push(sm70bits::load_shared(r, Some(r), 16, 4).map_err(bit)?);
            }
        } else if shape.nibble {
            // Two tickets a lookup: nibble q of the bag, times 8, is its entry's place (from 128).
            for q in g0 / 2..(g0 + gw) / 2 {
                let (word, shift, r) = (20 + (q / 8) as u8, 4 * (q % 8), FIRST_WEIGHT + 2 * (q - g0 / 2) as u8);
                if shift == 0 {
                    l.push(sm70ops::shl_imm(r, word, 3).map_err(ops)?);
                } else {
                    l.push(sm70bits::shr_imm(r, word, (shift - 3) as u8, false).map_err(bit)?);
                }
                l.push(sm70bits::lop_imm(r, r, 0x78, Logic::And).map_err(bit)?);
                l.push(sm70bits::load_shared(r, Some(r), 128, 2).map_err(bit)?);
            }
        } else {
            // Every ticket of the group opened once: weight p into its own register.
            for p in g0..g0 + gw {
                let at = p * shape.bits as u32;
                let (word, shift, r) = (20 + (at / 32) as u8, at % 32, FIRST_WEIGHT + (p - g0) as u8);
                if let (false, Some(words)) = (shape.lookup, shape.fixed_bag) {
                    l.push(sm70::mov_imm(r, shape.codebook[ticket(shape.bits, &words, p) as usize].to_bits()).map_err(enc)?);
                    continue;
                }
                match shift {
                    0 => {
                        l.push(sm70ops::shl_imm(r, word, 2).map_err(ops)?);
                        l.push(sm70bits::lop_imm(r, r, mask, Logic::And).map_err(bit)?);
                    }
                    2 => l.push(sm70bits::lop_imm(r, word, mask, Logic::And).map_err(bit)?),
                    s => {
                        l.push(sm70bits::shr_imm(r, word, (s - 2) as u8, false).map_err(bit)?);
                        l.push(sm70bits::lop_imm(r, r, mask, Logic::And).map_err(bit)?);
                    }
                }
                l.push(sm70bits::load_shared_32(r, Some(r), 0).map_err(bit)?);
            }
        }
        if gi + 1 == groups {
            l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(ops)?);
            if shape.prefetch {
                // The next tile's bag, asked for now (the bag's registers are free after its last group): R1 already holds the next tile's number.
                l.push(sm70ops::iadd3(14, 9, 1).map_err(ops)?);
                load(&mut l, 14)?;
            }
        }
        l.push(sm70::mov_imm(0, 0).map_err(enc)?);
        end(&mut l, 1)?;
        let round_top = l.len();
        for p in g0..g0 + gw {
            let r = acc(p % 4);
            l.push(sm70fp::ffma(r, r, FIRST_WEIGHT + (p - g0) as u8, 8).map_err(fp)?);
        }
        l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(ops)?);
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, shape.rounds).map_err(ops)?);
        let back = -16 * (l.len() as i32 + 1 - round_top as i32);
        l.push(sm70ops::bra(back, Some((0, false))).map_err(ops)?);
        round_instructions = (l.len() - round_top) as u32;
        end(&mut l, 2)?;
    }
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, shape.tiles).map_err(ops)?);
    let back = -16 * (l.len() as i32 + 1 - tile_top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(ops)?);
    let open_instructions = (l.len() - tile_top) as u32 - groups * round_instructions;
    l.push(sm70fp::fadd(6, 6, acc(1)).map_err(fp)?);
    l.push(sm70fp::fadd(acc(2), acc(2), acc(3)).map_err(fp)?);
    l.push(sm70fp::fadd(6, 6, acc(2)).map_err(fp)?);
    l.push(sm70::mov_imm(2, shape.out as u32).map_err(enc)?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(ops)?);
    l.push(sm70::mov_imm(3, (shape.out >> 32) as u32).map_err(enc)?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, 6, 0).map_err(enc)?);
    if let Some(stats) = shape.timed {
        end(&mut l, 3)?;
        // Thread 0 of the block (R11 = 0) stores the four sums at stats + 16 * block; R9 - R11 is block * threads a block.
        l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 11, 1).map_err(ops)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(sm70::mov_imm(2, stats as u32).map_err(enc)?);
        l.push(sm70ops::iadd3_imm(4, 9, 0).map_err(ops)?);
        l.push(sm70bits::shr_imm(4, 4, per_block.trailing_zeros() as u8, false).map_err(bit)?);
        l.push(sm70fp::imad_imm(2, 4, 16, 2).map_err(fp)?);
        l.push(sm70::mov_imm(3, (stats >> 32) as u32).map_err(enc)?);
        for k in 0..4 {
            l.push(sm70::nop());
            l.push(sm70::store_global_32(2, stage(k), 4 * k as i32).map_err(enc)?);
        }
        let after = l.len();
        l[skip] = sm70ops::bra(16 * (after as i32 - skip as i32 - 1), Some((1, false))).map_err(ops)?;
    }
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|e| Error::Encode(format!("scheduling: {e}")))?;
    crate::sm70sync::finish(&mut l).map_err(|e| Error::Encode(format!("the barrier's scheduling: {e}")))?;
    let highest = FIRST_WEIGHT as u32 + gw - 1 + if timed { 7 } else { 0 };
    Ok(Built { words: l.concat(), registers: highest + 1 + sm70::RESERVED_GPRS, shared_bytes: if shape.byte_table { 16 + 4096 } else if shape.nibble { 256 } else { 4 * levels as u32 }, barriers: shape.byte_table as u8, open_instructions, round_instructions })
}
