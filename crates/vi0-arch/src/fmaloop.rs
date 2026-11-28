//! The kernel that measures what the card's cores can compute when memory does not hold them
//! back: every thread does fused multiply-adds on registers only, `PER_ROUND` a round, with a
//! counter, a compare and a branch a round, and stores one word at the end.
//!
//! It is the kernel of run 30 on the real card (RTX 4070), where it reached 14.84 teraflops
//! with one chain a thread and 1048576 threads in blocks of 256 (docs/GPU.md). It is not a
//! matrix product: nothing is loaded from memory in its loop.
//!
//! Three things can be set: how the threads are laid out (a grid of blocks, in one or two
//! dimensions), how many chains of multiply-adds a thread has that do not wait for each other
//! (1, 2 or 4), and whether the multiplier of each multiply-add is a constant or a weight
//! swapped in from a ticket right before the multiply (the owner's "Disguised Bits": the
//! tickets of one 128-bit bag are held in four registers, the codebook lies in the block's
//! shared memory, and each multiply-add brings its ticket to "4 * ticket" by a shift and an
//! AND and loads its weight from shared memory).
//!
//! Facts measured on the card that this module keeps: a NOP stands right before every store;
//! the register count is the highest register used + 1 + `sm70::RESERVED_GPRS`; the scheduling
//! is NAK's real one (`sm70timed`), which was right in every launch where a compare's delay
//! before its branch was not cut short.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};

/// Multiply-adds a round of the loop.
pub const PER_ROUND: u32 = 16;

/// How the kernel is shaped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Where the threads store: thread i stores at `out + 4 * i`.
    pub out: u64,
    /// Blocks in x and y.
    pub grid: [u32; 2],
    /// Threads of a block in x and y.
    pub block: [u32; 2],
    /// Chains of multiply-adds a thread: 1, 2, 4, 8 or 16 (8 and 16 only without tickets).
    pub chains: u8,
    /// Multiply-adds a round of the loop: 16, 32, 64 or 128 (`PER_ROUND` = 16 is run 30's and the
    /// champion's; with tickets it must be 16). More a round means fewer counter, compare and
    /// branch instructions for each multiply-add.
    pub per_round: u32,
    /// The launch descriptor's register count is at least this (0: just what the kernel uses).
    /// For asking the card what a kernel with more registers a thread costs, with the same code.
    pub registers_floor: u32,
    /// Rounds of the loop, at least 1.
    pub rounds: u32,
    /// The constant multiplier (not used with tickets).
    pub mul: f32,
    /// The addend of every multiply-add.
    pub add: f32,
    /// With `Some`, the multiplier of multiply-add i of a round is `codebook[ticket i]`, the
    /// tickets being the first 16 of this bag of 4-bit tickets.
    pub tickets: Option<Tickets>,
    /// STAGE TIMING (`crate::stagetime`, for asking where the time goes): with `Some(address)`
    /// every thread counts the cycles of four stages (setup, the multiply-add loop, the chains
    /// summed, the store) and thread 0 of each block stores the four sums at `address + 16 *
    /// block`. The block must have a power of two of threads. Same result; 15 instructions more.
    pub timed: Option<u64>,
    /// ROUND TRACE (not with `timed` or tickets): with `Some(address)` every warp reads the SM's
    /// cycle counter at the top of every round of the loop and after its multiply-adds, and the
    /// warps of every `TRACE_STRIDE`-th block store the readings at `address`: warp w of sampled
    /// block q from word (q * warps + w) * rounds * 2, round after round (top, after the
    /// multiply-adds). A reading is CS2R, a NOP and a store, put in as three NOPs while the kernel
    /// is scheduled and written in after (as in `snipermm`'s tile-loop trace).
    pub trace: Option<u64>,
}

/// Every TRACE_STRIDE-th block's warps store their readings.
pub const TRACE_STRIDE: u32 = 4096;

/// (sampled blocks, warps a block, rounds, words a round).
pub fn trace_layout(shape: &Shape) -> (u32, u32, u32, u32) {
    let blocks = shape.grid[0] * shape.grid[1];
    (blocks.div_ceil(TRACE_STRIDE), (shape.block[0] * shape.block[1]).div_ceil(32), shape.rounds, 2)
}

/// The stages of the timing.
pub const STAGES: [&str; 4] = ["setup", "the multiply-add loop (FIRING)", "the chains summed", "the store"];

/// One bag of 4-bit tickets and the codebook its tickets point into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tickets {
    pub bag: [u32; 4],
    pub codebook: [f32; 16],
}

/// What made the kernel impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Chains { chains: u8 },
    PerRound { per_round: u32 },
    Rounds,
    Layout { grid: [u32; 2], block: [u32; 2] },
    Out { out: u64, threads: u64 },
    Encode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Chains { chains } => write!(f, "{chains} chains a thread: it must be 1, 2, 4, 8 or 16, and at most 4 with tickets"),
            Error::PerRound { per_round } => write!(f, "{per_round} multiply-adds a round: it must be 16, 32, 64 or 128, and 16 with tickets"),
            Error::Rounds => write!(f, "the loop must run at least one round"),
            Error::Layout { grid, block } => write!(f, "a grid of {} x {} blocks of {} x {} threads cannot be launched: every size must be at least 1, a block at most 1024 threads, and the threads in all at most 2^30", grid[0], grid[1], block[0], block[1]),
            Error::Out { out, threads } => write!(f, "the results of {threads} threads at {out:#x} are not on a multiple of 4 bytes or pass a 4 GiB boundary"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// Threads the shape launches.
pub fn threads(shape: &Shape) -> u64 {
    shape.grid[0] as u64 * shape.grid[1] as u64 * shape.block[0] as u64 * shape.block[1] as u64
}

/// Floating-point operations of one launch: two for each multiply-add (the final additions of
/// the chains are not counted).
pub fn operations(shape: &Shape) -> u64 {
    threads(shape) * shape.rounds as u64 * shape.per_round as u64 * 2
}

/// The multiplier of multiply-add `i` of a round.
pub fn multiplier(shape: &Shape, i: u32) -> f32 {
    match &shape.tickets {
        None => shape.mul,
        Some(t) => t.codebook[(t.bag[(i / 8) as usize] >> (4 * (i % 8)) & 15) as usize],
    }
}

/// The word every thread must store, in the kernel's own order of operations: each chain
/// starts at 1.0; multiply-add i of a round goes to chain i mod chains; the chains are summed
/// in pairs: neighbours first, then pairs of pairs (4 chains: (acc0 + acc1) + (acc2 + acc3)).
/// The fused multiply-add is given by the caller (core has none).
pub fn expected(shape: &Shape, fma: &dyn Fn(f32, f32, f32) -> f32) -> u32 {
    let c = shape.chains.clamp(1, 16) as usize;
    let mut acc = [1.0f32; 16];
    for _ in 0..shape.rounds {
        for i in 0..shape.per_round {
            let k = i as usize % c;
            acc[k] = fma(acc[k], multiplier(shape, i % PER_ROUND), shape.add);
        }
    }
    let mut stride = 1;
    while stride < c {
        let mut i = 0;
        while i + stride < c {
            acc[i] = acc[i] + acc[i + stride];
            i += 2 * stride;
        }
        stride *= 2;
    }
    acc[0].to_bits()
}

/// What `build` gives: the instruction words, the launch descriptor's register count and the
/// shared memory a block needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
}

/// The kernel. Registers: R0 the counter; R2:R3 the store address; R6, R16, R17, R18 the
/// accumulators; R7 the constant multiplier; R8 the addend; R10..R13 the thread's number;
/// with tickets R20..R23 the bag, R24 a ticket's offset, R25 its weight, R26 a codebook value
/// on its way to shared memory.
pub fn build(shape: &Shape) -> Result<Built, Error> {
    let enc = |e: sm70::Error| Error::Encode(format!("{e}"));
    let ops = |e: sm70ops::Error| Error::Encode(format!("{e}"));
    let fp = |e: sm70fp::Error| Error::Encode(format!("{e}"));
    let bits = |e: sm70bits::Error| Error::Encode(format!("{e}"));
    if !matches!(shape.chains, 1 | 2 | 4 | 8 | 16) || (shape.tickets.is_some() && shape.chains > 4) {
        return Err(Error::Chains { chains: shape.chains });
    }
    if !matches!(shape.per_round, 16 | 32 | 64 | 128) || (shape.tickets.is_some() && shape.per_round != PER_ROUND) {
        return Err(Error::PerRound { per_round: shape.per_round });
    }
    if shape.rounds == 0 {
        return Err(Error::Rounds);
    }
    let (g, b) = (shape.grid, shape.block);
    let per_block = b[0] as u64 * b[1] as u64;
    if g[0] == 0 || g[1] == 0 || b[0] == 0 || b[1] == 0 || per_block > 1024 || threads(shape) > 1 << 30 {
        return Err(Error::Layout { grid: g, block: b });
    }
    if shape.out % 4 != 0 || (shape.out & 0xFFFF_FFFF) + 4 * threads(shape) > 1 << 32 {
        return Err(Error::Out { out: shape.out, threads: threads(shape) });
    }
    let acc = |c: u8| if c == 0 { 6 } else { 15 + c };
    let mut l: Vec<Inst> = Vec::new();
    let timed = shape.timed.is_some();
    let tracing = shape.trace.is_some();
    if tracing && (timed || shape.tickets.is_some()) {
        return Err(Error::Layout { grid: g, block: b });
    }
    // The trace's registers: the reading, a scratch, and the store's address (an even pair), above the chains.
    let (t_now, t_tmp, t_ptr) = (32u8, 33u8, 34u8);
    let mut trace_at: Vec<(usize, u8, i32)> = Vec::new();
    if let Some(at) = shape.trace {
        let (blocks, warps, rounds, words) = trace_layout(shape);
        let total = blocks as u64 * warps as u64 * rounds as u64 * words as u64 * 4;
        if at % 4 != 0 || (at & 0xFFFF_FFFF) + total > 1 << 32 || !per_block.is_power_of_two() || per_block < 32 {
            return Err(Error::Out { out: at, threads: total });
        }
        // P3: this block stores (its number % TRACE_STRIDE == 0); the address of warp w of sampled block q.
        l.push(sm70ops::s2r(t_now, sm70ops::SV_CTAID_X).map_err(ops)?);
        l.push(sm70ops::s2r(t_tmp, sm70fp::SV_CTAID_Y).map_err(ops)?);
        l.push(sm70fp::imad_imm(t_now, t_tmp, g[0], t_now).map_err(fp)?);
        l.push(sm70bits::lop_imm(t_tmp, t_now, TRACE_STRIDE - 1, Logic::And).map_err(bits)?);
        l.push(sm70ops::isetp_imm(3, Cmp::Eq, false, t_tmp, 0).map_err(ops)?);
        l.push(sm70bits::shr_imm(t_now, t_now, TRACE_STRIDE.trailing_zeros() as u8, false).map_err(bits)?);
        l.push(sm70ops::s2r(t_tmp, sm70ops::SV_TID_X).map_err(ops)?);
        l.push(sm70ops::s2r(t_ptr, sm70fp::SV_TID_Y).map_err(ops)?);
        l.push(sm70fp::imad_imm(t_tmp, t_ptr, b[0], t_tmp).map_err(fp)?);
        l.push(sm70bits::shr_imm(t_tmp, t_tmp, 5, false).map_err(bits)?);
        l.push(sm70fp::imad_imm(t_now, t_now, warps, t_tmp).map_err(fp)?);
        l.push(sm70::mov_imm(t_ptr, at as u32).map_err(enc)?);
        l.push(sm70fp::imad_imm(t_ptr, t_now, 4 * rounds * words, t_ptr).map_err(fp)?);
        l.push(sm70::mov_imm(t_ptr + 1, (at >> 32) as u32).map_err(enc)?);
    }
    if timed && !per_block.is_power_of_two() {
        return Err(Error::Layout { grid: g, block: b });
    }
    // The timing's registers: R40..R43 the sums, R44..R46 the clock.
    let stage = |k: u32| (40 + k) as u8;
    let clock = crate::stagetime::Regs { now: 44, tmp: 45, minus_last: 46 };
    let end = |l: &mut Vec<Inst>, k: u32| -> Result<(), Error> {
        if timed {
            crate::stagetime::end(l, clock, stage(k)).map_err(|x| Error::Encode(format!("{x}")))?;
        }
        Ok(())
    };
    if timed {
        for k in 0..4 {
            l.push(sm70::mov_imm(stage(k), 0).map_err(enc)?);
        }
        crate::stagetime::start(&mut l, clock).map_err(|x| Error::Encode(format!("{x}")))?;
    }
    // The thread's number: ((block y * grid x + block x) * threads a block) + thread y * block x + thread x.
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(ops)?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(ops)?);
    l.push(sm70fp::imad_imm(10, 11, g[0], 10).map_err(fp)?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(ops)?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(ops)?);
    l.push(sm70fp::imad_imm(11, 13, b[0], 11).map_err(fp)?);
    l.push(sm70fp::imad_imm(10, 10, per_block as u32, 11).map_err(fp)?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(ops)?);
    l.push(sm70::mov_imm(0, 0).map_err(enc)?);
    l.push(sm70::mov_imm(8, shape.add.to_bits()).map_err(enc)?);
    for c in 0..shape.chains {
        l.push(sm70::mov_imm(acc(c), 1.0f32.to_bits()).map_err(enc)?);
    }
    let mut shared_bytes = 0;
    match &shape.tickets {
        None => l.push(sm70::mov_imm(7, shape.mul.to_bits()).map_err(enc)?),
        Some(t) => {
            for (v, value) in t.codebook.iter().enumerate() {
                l.push(sm70::mov_imm(26, value.to_bits()).map_err(enc)?);
                l.push(sm70::nop());
                l.push(sm70bits::store_shared_32(None, 26, 4 * v as i32).map_err(bits)?);
            }
            for (w, word) in t.bag.iter().enumerate() {
                l.push(sm70::mov_imm(20 + w as u8, *word).map_err(enc)?);
            }
            shared_bytes = 64;
        }
    }
    end(&mut l, 0)?;
    let top = l.len();
    if tracing {
        trace_at.push((l.len(), 0, 0));
        l.extend([sm70::nop(), sm70::nop(), sm70::nop()]);
    }
    for i in 0..shape.per_round {
        let r = acc((i % shape.chains as u32) as u8);
        if shape.tickets.is_some() {
            // Ticket i lies at bits 4 * (i % 8) of word i / 8: bring it to 4 * ticket.
            let (word, shift) = (20 + (i / 8) as u8, 4 * (i % 8));
            if shift == 0 {
                l.push(sm70ops::shl_imm(24, word, 2).map_err(ops)?);
            } else {
                l.push(sm70bits::shr_imm(24, word, (shift - 2) as u8, false).map_err(bits)?);
            }
            l.push(sm70bits::lop_imm(24, 24, 15 << 2, Logic::And).map_err(bits)?);
            l.push(sm70bits::load_shared_32(25, Some(24), 0).map_err(bits)?);
            l.push(sm70fp::ffma(r, r, 25, 8).map_err(fp)?);
        } else {
            l.push(sm70fp::ffma(r, r, 7, 8).map_err(fp)?);
        }
    }
    if tracing {
        trace_at.push((l.len(), 0, 4));
        l.extend([sm70::nop(), sm70::nop(), sm70::nop()]);
        trace_at.push((l.len(), 1, 8));
        l.push(sm70::nop());
    }
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(ops)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, shape.rounds).map_err(ops)?);
    // Back to the first instruction of the round, counted from the instruction after the branch.
    let back = -16 * (l.len() as i32 + 1 - top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(ops)?);
    end(&mut l, 1)?;
    // The chains summed in pairs: neighbours first, then pairs of pairs.
    let mut stride = 1u8;
    while stride < shape.chains {
        let mut i = 0u8;
        while i + stride < shape.chains {
            l.push(sm70fp::fadd(acc(i), acc(i), acc(i + stride)).map_err(fp)?);
            i += 2 * stride;
        }
        stride *= 2;
    }
    end(&mut l, 2)?;
    l.push(sm70::mov_imm(2, shape.out as u32).map_err(enc)?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(ops)?);
    l.push(sm70::mov_imm(3, (shape.out >> 32) as u32).map_err(enc)?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, 6, 0).map_err(enc)?);
    if let Some(stats) = shape.timed {
        end(&mut l, 3)?;
        // Thread 0 of the block (R11 = 0) stores the sums at stats + 16 * block; block = (R10 / 4) >> log2(threads a block).
        l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 11, 1).map_err(ops)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(sm70bits::shr_imm(12, 10, 2 + per_block.trailing_zeros() as u8, false).map_err(bits)?);
        l.push(sm70::mov_imm(2, stats as u32).map_err(enc)?);
        l.push(sm70fp::imad_imm(2, 12, 16, 2).map_err(fp)?);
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
    // The trace written into its placeholders (as in snipermm): each keeps at least the delay and
    // the waits the scheduler gave the placeholder; the store reads its register on scoreboard 4.
    {
        use crate::sm70sched::{self, Deps};
        let sch = |e: sm70sched::Error| Error::Encode(format!("{e}"));
        for &(at, kind, val) in &trace_at {
            let keep = |l: &Vec<Inst>, j: usize| sm70sched::read(l[j][3]);
            if kind == 0 {
                let (d0, d1, d2) = (keep(&l, at), keep(&l, at + 1), keep(&l, at + 2));
                let mut c = crate::stagetime::clock(t_now);
                sm70sched::apply(&mut c, &Deps { delay: d0.delay.max(4), yld: d0.yld, wr_bar: None, rd_bar: None, wait_mask: d0.wait_mask | 1 << 4, reuse_mask: 0 }).map_err(sch)?;
                l[at] = c;
                let mut nop = sm70::nop();
                sm70sched::apply(&mut nop, &Deps { delay: d1.delay.max(1), yld: d1.yld, wr_bar: None, rd_bar: None, wait_mask: d1.wait_mask, reuse_mask: 0 }).map_err(sch)?;
                l[at + 1] = nop;
                let mut st = sm70::store_global_32(t_ptr, t_now, val).map_err(enc)?;
                st[0] = st[0] & !(0xF << 12) | 3 << 12;
                sm70sched::apply(&mut st, &Deps { delay: d2.delay.max(1), yld: d2.yld, wr_bar: None, rd_bar: Some(4), wait_mask: d2.wait_mask, reuse_mask: 0 }).map_err(sch)?;
                l[at + 2] = st;
            } else {
                let d0 = keep(&l, at);
                let mut bp = sm70ops::iadd3_imm(t_ptr, t_ptr, val as u32).map_err(ops)?;
                sm70sched::apply(&mut bp, &Deps { delay: d0.delay.max(1), yld: d0.yld, wr_bar: None, rd_bar: None, wait_mask: d0.wait_mask | 1 << 4, reuse_mask: 0 }).map_err(sch)?;
                l[at] = bp;
            }
        }
    }
    let highest = if timed { 46 } else if tracing { t_ptr as u32 + 1 } else if shape.tickets.is_some() { 26 } else { 18u32.max(15 + shape.chains as u32 - 1) };
    Ok(Built { words: l.concat(), registers: (highest + 1 + sm70::RESERVED_GPRS).max(shape.registers_floor), shared_bytes })
}

/// The setting that did best on the real card, and what it measured there: bench_stable's
/// first run (run 36, docs/GPU.md), 8192 x 8192 threads, the median of 450 launches over 60 s.
/// Every word checked was the processor's; the run's own end check flagged its timestamps and
/// the card's clock was not measured, so the figure stands until a clean run replaces it.
pub const BEST: Option<Best> = Some(Best { grid: [512, 512], block: [16, 16], chains: 4, teraflops: 16.4931 });

/// A measured best setting: the layout, the chains, and the sustained teraflops it gave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    pub grid: [u32; 2],
    pub block: [u32; 2],
    pub chains: u8,
    pub teraflops: f32,
}
