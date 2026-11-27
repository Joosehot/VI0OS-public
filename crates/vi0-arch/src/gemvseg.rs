//! The decode GEMV y = W x, ONE KERNEL FOR EVERY KIND OF WEIGHTS: 32-bit floats, uncompressed
//! BF16, 2-bit gladiator tickets, and lossless gladiators. Everything but the fetch of a group's
//! 16 weights is the same code, so the kinds are compared with nothing else changed, and the
//! lossless kernel gives the BF16 kernel's bits by construction (both are checked against the
//! processor).
//!
//! - MANY THREADS A ROW AND MANY ROWS A BLOCK: a row of n weights is cut into `chunks` chunks;
//!   thread (row, c) sums its chunk with four accumulators; a block has `threads` threads,
//!   `threads / chunks` rows; the block adds each row's chunk sums in order through shared memory
//!   and one barrier. The order of operations is fixed (`expected_row_values`).
//! - 128-BIT LOADS: a group's 16 floats are four 128-bit loads, 16 BF16 weights two, 64 2-bit
//!   tickets one; x four a group (from the card's memory, or from shared memory with `x_shared`).
//! - 2-BIT TICKETS: two tickets a 64-bit lookup in the nibble table (`crate::fedloop`'s: 16
//!   entries in 16 bank pairs, no bank conflict), written by every thread itself.
//! - LOSSLESS: independent segments with stored start offsets, the decode table in shared memory
//!   (copied there once a block), every weight decoded once (`crate::lossloop::decode_group`).
//! - X IN SHARED MEMORY (`x_shared`): the block copies x once into its shared memory, and every
//!   thread then reads x there.

use alloc::{format, vec::Vec};

use crate::lossloop::{check, copy_table, decode_group, e, Coded, Error, WEIGHTS};
use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};

/// Where the weights come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weights {
    /// 32-bit floats, row by row.
    Float { w: u64 },
    /// Uncompressed BF16, two a word (the first lower), row by row.
    Plain { w: u64 },
    /// 2-bit tickets, sixteen a word (ticket j of the matrix at bit 2 * (j mod 16) of word j / 16,
    /// row by row), and the four values they stand for.
    Tickets2 { w: u64, codebook: [f32; 4] },
    /// Lossless gladiators, segments of `seg` weights (row r's chunk c, segment s is segment
    /// (r * n + c * n / chunks) / seg + s).
    Lossless { coded: Coded, seg: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub weights: Weights,
    pub x: u64,
    pub y: u64,
    pub m: u32,
    pub n: u32,
    /// Threads a row: 1, 2, 4, 8, 16 or 32.
    pub chunks: u32,
    /// Threads a block: 256, 512 or 1024 (`threads / chunks` rows a block).
    pub threads: u32,
    /// x copied once a block into shared memory and read there.
    pub x_shared: bool,
    /// Stage timing: thread 0 of each block stores four sums at `address + 16 * block`.
    pub timed: Option<u64>,
}

/// The stages of the timing.
pub const STAGES: [&str; 4] = ["setup (tables, x copied, pointers)", "FEEDING (the weights loaded and, for gladiators, opened)", "x loaded and the multiply-adds", "the chunks' sums added and stored"];

/// The launch: [m / (threads / chunks), 1, 1] blocks of [threads, 1, 1].
pub fn grid(s: &Shape) -> ([u32; 3], [u32; 3]) {
    ([s.m / (s.threads / s.chunks), 1, 1], [s.threads, 1, 1])
}

/// Two operations a multiply-add.
pub fn operations(s: &Shape) -> u64 {
    2 * s.m as u64 * s.n as u64
}

/// Bytes of weights a launch loads from the card's memory (x and y not counted).
pub fn weight_bytes(s: &Shape) -> u64 {
    let t = s.m as u64 * s.n as u64;
    match s.weights {
        Weights::Float { .. } => 4 * t,
        Weights::Plain { .. } => 2 * t,
        Weights::Tickets2 { .. } => t / 4,
        Weights::Lossless { .. } => 0,
    }
}

/// y[row] in the kernel's order: for each chunk c, four accumulators from +0.0, weight j of the
/// chunk (j ascending) multiplied by x[j] and added into accumulator j mod 4 (fused), the chunk's
/// sum (acc0 + acc1) + (acc2 + acc3); then y = sum0, y = y + sum1, ... in the order of c.
pub fn expected_row_values(row: &[f32], x: &[f32], chunks: u32, fma: &dyn Fn(f32, f32, f32) -> f32) -> u32 {
    let len = row.len() / chunks as usize;
    let mut y = 0f32;
    for c in 0..chunks as usize {
        let mut acc = [0f32; 4];
        for j in c * len..(c + 1) * len {
            acc[j % 4] = fma(row[j], x[j], acc[j % 4]);
        }
        let sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        y = if c == 0 { sum } else { y + sum };
    }
    y.to_bits()
}

/// `expected_row_values` for BF16 weights.
pub fn expected_row(row: &[u16], x: &[f32], chunks: u32, fma: &dyn Fn(f32, f32, f32) -> f32) -> u32 {
    let values: Vec<f32> = row.iter().map(|w| f32::from_bits((*w as u32) << 16)).collect();
    expected_row_values(&values, x, chunks, fma)
}

/// What `build` gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
    pub barriers: u8,
}

/// The registers rounded up to 8, and warps an SM holds by registers, threads and shared memory
/// (Ada: 65536 registers, 1536 threads, 100 KiB of shared memory and 24 blocks an SM): computed
/// from the kernel's numbers, not measured.
pub fn occupancy(registers: u32, shared_bytes: u32, threads: u32) -> (u32, u32) {
    let r = (registers + 7) / 8 * 8;
    let warps_a_block = threads / 32;
    let by_regs = 65536 / (r * threads).max(1);
    let by_threads = 1536 / threads;
    let by_shared = if shared_bytes == 0 { 24 } else { (100 * 1024) / (shared_bytes + 1024) };
    let blocks = by_regs.min(by_threads).min(by_shared).min(24);
    (blocks, blocks * warps_a_block)
}

/// The kernel. Registers: R0 the group counter, R1 the segment counter, R2:R3 the x pointer (with
/// `x_shared` R2 is its place in shared memory), R4:R5 a load's address, R6:R7 the weights'
/// pointer, R8 the row, R9 the chunk, R10 the block, R11 the thread's index, R12 the plane's low
/// half (lossless), R13 scratch, R14 the segment, R15 the stream's low half, R19 the offsets' low
/// half, R20..R31 the decode, R32..R47 a group's weights, R48..R63 its 16 elements of x,
/// R64..R67 the accumulators, R68..R74 the timing.
pub fn build(s: &Shape) -> Result<Built, Error> {
    let c = s.chunks;
    let t = s.threads;
    if !matches!(t, 256 | 512 | 1024) || !matches!(c, 1 | 2 | 4 | 8 | 16 | 32) || s.m == 0 || s.m % (t / c) != 0 {
        return Err(Error::Shape(format!("blocks of {t} threads, {c} threads a row, {} rows: the block must have 256, 512 or 1024 threads, the threads a row a power of two up to 32, the rows a multiple of {}", s.m, t / c.max(1))));
    }
    let len = s.n / c;
    let (seg, sub) = match s.weights { Weights::Lossless { seg, .. } => (seg, 1), Weights::Tickets2 { .. } => (64, 4), _ => (16, 1) };
    if s.n == 0 || s.n % c != 0 || len % seg != 0 || !matches!(seg, 16 | 32 | 64 | 128) {
        return Err(Error::Shape(format!("rows of {} weights in {c} chunks with segments of {seg}: a chunk must be a whole number of segments (16, 32, 64 or 128 weights)", s.n)));
    }
    if s.x_shared && s.n % (4 * t) != 0 {
        return Err(Error::Shape(format!("x of {} floats cannot be copied by {t} threads four at a time", s.n)));
    }
    check("x", s.x, 4 * s.n as u64, 16)?;
    check("y", s.y, 4 * s.m as u64, 4)?;
    let total = s.m as u64 * s.n as u64;
    match s.weights {
        Weights::Float { w } => check("w", w, 4 * total, 16)?,
        Weights::Plain { w } => check("w", w, 2 * total, 16)?,
        Weights::Tickets2 { w, .. } => check("w", w, total / 4, 16)?,
        Weights::Lossless { coded, seg } => {
            check("the stream", coded.stream, 4 * coded.stream_words as u64 + 8, 4)?;
            check("the offsets", coded.offsets, 4 * (total / seg as u64), 4)?;
            check("the table", coded.table, 4 * crate::lossless::TABLE_WORDS as u64, 4)?;
            check("the plane", coded.plane, total, 16)?;
        }
    }
    let lossless = matches!(s.weights, Weights::Lossless { .. });
    // Shared memory: the table (lossless 16 KiB, 2-bit tickets 128 bytes), then x, then the chunks' sums.
    let table_bytes = match s.weights { Weights::Lossless { .. } => 4 * crate::lossless::TABLE_WORDS as u32, Weights::Tickets2 { .. } => 128, _ => 0 };
    let xoff = table_bytes;
    let part = xoff + if s.x_shared { 4 * s.n } else { 0 };
    let timed = s.timed.is_some();
    let stage = |k: u32| (68 + k) as u8;
    let clock = crate::stagetime::Regs { now: 72, tmp: 73, minus_last: 74 };
    let end = |l: &mut Vec<Inst>, k: u32| -> Result<(), Error> {
        if timed {
            crate::stagetime::end(l, clock, stage(k)).map_err(e)?;
        }
        Ok(())
    };
    let acc = |k: u32| (64 + k) as u8;
    let lg = |v: u32| v.trailing_zeros() as u8;
    let mut l: Vec<Inst> = Vec::new();
    if timed {
        for k in 0..4 {
            l.push(sm70::mov_imm(stage(k), 0).map_err(e)?);
        }
        crate::stagetime::start(&mut l, clock).map_err(e)?;
    }
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(e)?);
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(e)?);
    // The row: block * (threads / chunks) + thread / chunks; the chunk: thread mod chunks.
    l.push(sm70bits::shr_imm(8, 11, lg(c), false).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 10, t / c, 8).map_err(e)?);
    l.push(sm70bits::lop_imm(9, 11, c - 1, Logic::And).map_err(e)?);
    for k in 0..4 {
        l.push(sm70::mov_imm(acc(k), 0).map_err(e)?);
    }
    // The tables.
    match s.weights {
        Weights::Lossless { coded, .. } => copy_table(&mut l, coded.table, t)?,
        Weights::Tickets2 { codebook, .. } => {
            // Entry e at 8 e: the values of ticket e mod 4 and ticket e / 4; every thread writes the same values.
            for en in 0..16usize {
                for (half, v) in [codebook[en & 3], codebook[en >> 2]].iter().enumerate() {
                    l.push(sm70::mov_imm(13, v.to_bits()).map_err(e)?);
                    l.push(sm70::nop());
                    l.push(sm70bits::store_shared_32(None, 13, (8 * en + 4 * half) as i32).map_err(e)?);
                }
            }
        }
        _ => {}
    }
    // x: in shared memory (copied once a block) or in the card's memory.
    if s.x_shared {
        l.push(sm70::mov_imm(4, s.x as u32).map_err(e)?);
        l.push(sm70fp::imad_imm(4, 11, 16, 4).map_err(e)?);
        l.push(sm70::mov_imm(5, (s.x >> 32) as u32).map_err(e)?);
        l.push(sm70ops::shl_imm(13, 11, 4).map_err(e)?);
        let pieces = s.n / (4 * t);
        let mut i = 0;
        while i < pieces {
            let batch = (pieces - i).min(4);
            for k in 0..batch {
                l.push(sm70bits::load_global(48 + 4 * k as u8, 4, (16 * t * (i + k)) as i32, 4).map_err(e)?);
            }
            for k in 0..batch {
                for w in 0..4u32 {
                    l.push(sm70::nop());
                    l.push(sm70bits::store_shared_32(Some(13), 48 + (4 * k + w) as u8, (xoff + 16 * t * (i + k) + 4 * w) as i32).map_err(e)?);
                }
            }
            i += batch;
        }
        l.push(crate::sm70sync::bar());
        l.push(sm70::mov_imm(2, xoff).map_err(e)?);
        l.push(sm70fp::imad_imm(2, 9, 4 * len, 2).map_err(e)?);
    } else {
        l.push(sm70::mov_imm(2, s.x as u32).map_err(e)?);
        l.push(sm70fp::imad_imm(2, 9, 4 * len, 2).map_err(e)?);
        l.push(sm70::mov_imm(3, (s.x >> 32) as u32).map_err(e)?);
    }
    // The weights' pointer, or the lossless segments.
    match s.weights {
        Weights::Float { w } | Weights::Plain { w } | Weights::Tickets2 { w, .. } => {
            // w + bytes a weight * (row * n + chunk * len): 4, 2 or a quarter.
            let (num, den) = match s.weights { Weights::Float { .. } => (4, 1), Weights::Plain { .. } => (2, 1), _ => (1, 4) };
            l.push(sm70::mov_imm(6, w as u32).map_err(e)?);
            l.push(sm70fp::imad_imm(6, 8, s.n * num / den, 6).map_err(e)?);
            l.push(sm70fp::imad_imm(6, 9, len * num / den, 6).map_err(e)?);
            l.push(sm70::mov_imm(7, (w >> 32) as u32).map_err(e)?);
        }
        Weights::Lossless { coded, seg } => {
            l.push(sm70::mov_imm(14, 0).map_err(e)?);
            l.push(sm70fp::imad_imm(14, 8, s.n / seg, 14).map_err(e)?);
            l.push(sm70fp::imad_imm(14, 9, len / seg, 14).map_err(e)?);
            l.push(sm70::mov_imm(12, coded.plane as u32).map_err(e)?);
            l.push(sm70::mov_imm(15, coded.stream as u32).map_err(e)?);
            l.push(sm70::mov_imm(19, coded.offsets as u32).map_err(e)?);
        }
    }
    l.push(sm70::mov_imm(1, 0).map_err(e)?);
    end(&mut l, 0)?;
    let seg_top = l.len();
    if let Weights::Lossless { coded, seg } = s.weights {
        l.push(sm70fp::imad_imm(4, 14, 4, 19).map_err(e)?);
        l.push(sm70::mov_imm(5, (coded.offsets >> 32) as u32).map_err(e)?);
        l.push(sm70ops::load_global_32(24, 4, 0).map_err(e)?);
        l.push(sm70fp::imad_imm(24, 24, 4, 15).map_err(e)?);
        l.push(sm70::mov_imm(26, 0).map_err(e)?);
        l.push(sm70fp::imad_imm(13, 14, seg, 12).map_err(e)?);
    }
    l.push(sm70::mov_imm(0, 0).map_err(e)?);
    let group_top = l.len();
    if let Weights::Tickets2 { .. } = s.weights {
        // 64 tickets: one 128-bit load.
        l.push(sm70bits::load_global(20, 6, 0, 4).map_err(e)?);
        l.push(sm70ops::iadd3_imm(6, 6, 16).map_err(e)?);
    }
    for q in 0..sub {
        match s.weights {
            Weights::Float { .. } => {
                for k in 0..4u32 {
                    l.push(sm70bits::load_global(WEIGHTS + 4 * k as u8, 6, 16 * k as i32, 4).map_err(e)?);
                }
                l.push(sm70ops::iadd3_imm(6, 6, 64).map_err(e)?);
            }
            Weights::Plain { .. } => {
                l.push(sm70bits::load_global(20, 6, 0, 4).map_err(e)?);
                l.push(sm70bits::load_global(24, 6, 16, 4).map_err(e)?);
                for p in 0..16u32 {
                    let (word, r) = (20 + (p / 2) as u8, WEIGHTS + p as u8);
                    if p % 2 == 0 {
                        l.push(sm70ops::shl_imm(r, word, 16).map_err(e)?);
                    } else {
                        l.push(sm70bits::lop_imm(r, word, 0xFFFF_0000, Logic::And).map_err(e)?);
                    }
                }
                l.push(sm70ops::iadd3_imm(6, 6, 32).map_err(e)?);
            }
            Weights::Tickets2 { .. } => {
                // Word q of the bag: 16 tickets, eight nibbles, two weights a lookup.
                let word = 20 + q as u8;
                for k in 0..8u32 {
                    let r = WEIGHTS + 2 * k as u8;
                    if k == 0 {
                        l.push(sm70ops::shl_imm(r, word, 3).map_err(e)?);
                    } else {
                        l.push(sm70bits::shr_imm(r, word, (4 * k - 3) as u8, false).map_err(e)?);
                    }
                    l.push(sm70bits::lop_imm(r, r, 0x78, Logic::And).map_err(e)?);
                    l.push(sm70bits::load_shared(r, Some(r), 0, 2).map_err(e)?);
                }
            }
            Weights::Lossless { coded, .. } => {
                l.push(sm70ops::iadd3_imm(4, 13, 0).map_err(e)?);
                l.push(sm70::mov_imm(5, (coded.plane >> 32) as u32).map_err(e)?);
                l.push(sm70bits::load_global(20, 4, 0, 4).map_err(e)?);
                l.push(sm70::mov_imm(5, (coded.stream >> 32) as u32).map_err(e)?);
                decode_group(&mut l)?;
                l.push(sm70ops::iadd3_imm(13, 13, 16).map_err(e)?);
            }
        }
        end(&mut l, 1)?;
        for k in 0..4u32 {
            let off = (64 * q + 16 * k) as i32;
            if s.x_shared {
                l.push(sm70bits::load_shared(48 + 4 * k as u8, Some(2), off, 4).map_err(e)?);
            } else {
                l.push(sm70bits::load_global(48 + 4 * k as u8, 2, off, 4).map_err(e)?);
            }
        }
        for p in 0..16u32 {
            let a = acc(p % 4);
            l.push(sm70fp::ffma(a, WEIGHTS + p as u8, 48 + p as u8, a).map_err(e)?);
        }
        end(&mut l, 2)?;
    }
    l.push(sm70ops::iadd3_imm(2, 2, 64 * sub).map_err(e)?);
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, seg / (16 * sub)).map_err(e)?);
    let back = -16 * (l.len() as i32 + 1 - group_top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(e)?);
    if lossless {
        l.push(sm70ops::iadd3_imm(14, 14, 1).map_err(e)?);
    }
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, len / seg).map_err(e)?);
    let back = -16 * (l.len() as i32 + 1 - seg_top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(e)?);
    // The chunk's sum into shared memory, a barrier, and thread c = 0 of the row adds the row's sums in order and stores y.
    l.push(sm70fp::fadd(acc(0), acc(0), acc(1)).map_err(e)?);
    l.push(sm70fp::fadd(acc(2), acc(2), acc(3)).map_err(e)?);
    l.push(sm70fp::fadd(acc(0), acc(0), acc(2)).map_err(e)?);
    l.push(sm70ops::shl_imm(13, 11, 2).map_err(e)?);
    l.push(sm70::nop());
    l.push(sm70bits::store_shared_32(Some(13), acc(0), part as i32).map_err(e)?);
    l.push(crate::sm70sync::bar());
    l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 9, 1).map_err(e)?);
    let skip = l.len();
    l.push(sm70::nop());
    for k in 1..c {
        l.push(sm70bits::load_shared_32(acc(1), Some(13), (part + 4 * k) as i32).map_err(e)?);
        l.push(sm70fp::fadd(acc(0), acc(0), acc(1)).map_err(e)?);
    }
    l.push(sm70::mov_imm(4, s.y as u32).map_err(e)?);
    l.push(sm70fp::imad_imm(4, 8, 4, 4).map_err(e)?);
    l.push(sm70::mov_imm(5, (s.y >> 32) as u32).map_err(e)?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(4, acc(0), 0).map_err(e)?);
    let after = l.len();
    l[skip] = sm70ops::bra(16 * (after as i32 - skip as i32 - 1), Some((1, false))).map_err(e)?;
    if let Some(stats) = s.timed {
        end(&mut l, 3)?;
        l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 11, 1).map_err(e)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(sm70::mov_imm(4, stats as u32).map_err(e)?);
        l.push(sm70fp::imad_imm(4, 10, 16, 4).map_err(e)?);
        l.push(sm70::mov_imm(5, (stats >> 32) as u32).map_err(e)?);
        for k in 0..4 {
            l.push(sm70::nop());
            l.push(sm70::store_global_32(4, stage(k), 4 * k as i32).map_err(e)?);
        }
        let after = l.len();
        l[skip] = sm70ops::bra(16 * (after as i32 - skip as i32 - 1), Some((1, false))).map_err(e)?;
    }
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|x| Error::Encode(format!("scheduling: {x}")))?;
    crate::sm70sync::finish(&mut l).map_err(e)?;
    let highest = if timed { 74 } else { 67 };
    // A block's registers must fit an SM's 65536 (run 52: a block of 1024 threads of 72 registers was
    // never started; the card stopped the channel). Registers are given out 8 at a time.
    let registers = highest + 1 + sm70::RESERVED_GPRS;
    if (registers + 7) / 8 * 8 * t > 65536 {
        return Err(Error::Shape(format!("blocks of {t} threads of {registers} registers need more than an SM's 65536 registers")));
    }
    Ok(Built { words: l.concat(), registers: highest + 1 + sm70::RESERVED_GPRS, shared_bytes: part + 4 * t, barriers: 1 })
}
