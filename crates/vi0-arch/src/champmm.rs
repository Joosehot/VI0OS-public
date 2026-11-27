//! A matrix product C = A * B in 32-bit floats built ON THE CHAMPION: the 4-chain loop of
//! multiply-adds on registers (`crate::fmaloop`, 16.49 teraflops) is fast because its loop is
//! nothing but multiply-adds on registers. This kernel keeps that: every thread first brings
//! what it needs into REGISTERS, then runs a long straight run of multiply-adds on registers
//! only (no load, no store, no branch inside it), then goes for the next lot.
//!
//! - REGISTER TILE: a thread computes `tile.rows` x `tile.cols` elements of C, each in an
//!   accumulator register of its own (so every multiply-add of a step belongs to another chain).
//! - SHARED-MEMORY TILES, TWO BUFFERS: a block of `threads[0]` x `threads[1]` threads computes a
//!   block of C of BR = threads[1] * tile.rows rows and BC = threads[0] * tile.cols columns. The
//!   sum over j runs in tiles of `depth` steps; a tile's BR x depth elements of A and depth x BC
//!   elements of B stand in the block's shared memory. A IS STORED TRANSPOSED (element (row, j)
//!   at 4 * (j * BR + row)) so that the a values a thread needs for one step lie side by side.
//! - DOUBLE BUFFERING: before a thread computes tile kt it asks the card's memory for its share
//!   of tile kt + 1 (128-bit loads into registers); the loads travel while it computes; after
//!   computing it stores them into the OTHER buffer; one barrier; next tile.
//! - FLOAT4 LOADS: every load is 128 bits, from the card's memory and from shared memory; all
//!   addresses are multiples of 16.
//! - A GROUP: `group` steps of the sum at a time: (rows / 4 + cols / 4) * group shared loads fill
//!   the a and b registers of the group, then rows * cols * group multiply-adds in a row.
//!
//! THE ORDER OF OPERATIONS IS FIXED: an element of C is the plain sum over j, ascending, with one
//! accumulator from +0.0: exactly `crate::fpmatmul::element(.., 1, ..)`. No thread's result
//! depends on timing: a thread reads a buffer only after the barrier that follows its stores.
//!
//! Facts of the card kept: a NOP before every store; register count = highest register + 1 +
//! `sm70::RESERVED_GPRS`; NAK's real scheduling, then `sm70sync::finish` (the barrier's word
//! that holds a warp, run 45). The 128-bit shared load has not run on the card.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

use crate::fpkernels::Matrices;
use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};
use crate::sm70sync;
use crate::tilemm::Tile;

/// How the kernel is shaped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// A thread's tile of C in registers: rows 4 or 8, cols 4 or 8.
    pub tile: Tile,
    /// Threads of a block in x and y, each a power of two.
    pub threads: [u32; 2],
    /// Steps of the sum a shared tile: 8, 16 or 32.
    pub depth: u32,
    /// Steps a group (one run of multiply-adds): 4 or 8, dividing `depth`.
    pub group: u32,
    /// STAGE TIMING (`crate::stagetime`): with `Some(address)`, every thread counts the cycles it
    /// spends in each of `STAGES` stages, and thread 0 of each block stores the seven sums at
    /// `address + 4 * (7 * block of C + stage)`. The product is the same; the kernel is a little
    /// slower (5 instructions at the end of each stage).
    pub timed: Option<u64>,
}

/// The stages of the timing, in the order their sums are stored.
pub const STAGES: [&str; 7] = [
    "setup (addresses, accumulators to zero)",
    "asking the card's memory for the next tile (128-bit loads sent, not waited for)",
    "shared-memory loads of a group's values (128 bits each)",
    "multiply-adds on registers",
    "storing the next tile into shared memory (the wait for the card's memory lands here)",
    "the barrier",
    "storing the results",
];

/// What made the kernel impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Tile { rows: u8, cols: u8 },
    Threads { threads: [u32; 2] },
    Depth { depth: u32, group: u32 },
    Shape { what: &'static str, size: u32, multiple: u32 },
    Split { part: &'static str, chunks: u32, threads: u32 },
    Address { what: &'static str, at: u64 },
    Offset { what: &'static str, offset: u64 },
    Registers { highest: u32 },
    Encode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Tile { rows, cols } => write!(f, "tile {rows} x {cols}: rows and cols must each be 4 or 8"),
            Error::Threads { threads } => write!(f, "a block of {} x {} threads: each must be a power of two and the block at most 1024", threads[0], threads[1]),
            Error::Depth { depth, group } => write!(f, "depth {depth} with groups of {group}: the depth must be 8, 16 or 32 and the group 4 or 8, dividing it"),
            Error::Shape { what, size, multiple } => write!(f, "{what} = {size} is not a multiple of {multiple} (or the blocks of C in a row are not a power of two)"),
            Error::Split { part, chunks, threads } => write!(f, "the {chunks} chunks of the {part} part of a tile do not share out evenly over {threads} threads"),
            Error::Address { what, at } => write!(f, "{what} at {at:#x} is not a multiple of 16 bytes or passes a 4 GiB boundary"),
            Error::Offset { what, offset } => write!(f, "the {what} offset {offset} does not fit the 24-bit field"),
            Error::Registers { highest } => write!(f, "the kernel would need register R{highest}: more than R250"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// What `build` gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
    /// Always 1.
    pub barriers: u8,
    /// Instructions of one group, and how many of them are multiply-adds.
    pub group_instructions: u32,
    pub group_multiply_adds: u32,
}

struct Dims { rows: u32, cols: u32, t: u32, br: u32, bc: u32, d: u32, g: u32, tiles: u32, nb: u32, d4: u32, c4: u32, ca: u32, cb: u32, sa: u32, sb: u32 }

fn dims(mx: &Matrices, cfg: &Config) -> Result<Dims, Error> {
    let (rows, cols) = (cfg.tile.rows as u32, cfg.tile.cols as u32);
    if !matches!(rows, 4 | 8) || !matches!(cols, 4 | 8) {
        return Err(Error::Tile { rows: cfg.tile.rows, cols: cfg.tile.cols });
    }
    let [w0, w1] = cfg.threads;
    let t = w0 as u64 * w1 as u64;
    if w0 == 0 || w1 == 0 || !w0.is_power_of_two() || !w1.is_power_of_two() || t > 1024 {
        return Err(Error::Threads { threads: cfg.threads });
    }
    let (d, g) = (cfg.depth, cfg.group);
    if !matches!(d, 8 | 16 | 32) || !matches!(g, 4 | 8) || d % g != 0 {
        return Err(Error::Depth { depth: d, group: g });
    }
    let t = t as u32;
    let (br, bc) = (w1 * rows, w0 * cols);
    if mx.m == 0 || mx.m % br != 0 { return Err(Error::Shape { what: "m", size: mx.m, multiple: br }); }
    if mx.n == 0 || mx.n % bc != 0 || !(mx.n / bc).is_power_of_two() { return Err(Error::Shape { what: "n", size: mx.n, multiple: bc }); }
    if mx.k == 0 || mx.k % d != 0 { return Err(Error::Shape { what: "k", size: mx.k, multiple: d }); }
    let (d4, c4) = (d / 4, bc / 4);
    for (part, chunks, mult) in [("A", br * d / 4, d4), ("B", d * bc / 4, c4)] {
        if t % mult != 0 || chunks % t != 0 {
            return Err(Error::Split { part, chunks, threads: t });
        }
    }
    Ok(Dims { rows, cols, t, br, bc, d, g, tiles: mx.k / d, nb: mx.n / bc, d4, c4, ca: br * d / 4 / t, cb: d * bc / 4 / t, sa: t / d4, sb: t / c4 })
}

/// Blocks of C: the launch's grid is [items, 1, 1] and its block [threads[0] * threads[1], 1, 1].
pub fn grid(mx: &Matrices, cfg: &Config) -> Result<([u32; 3], [u32; 3]), Error> {
    let x = dims(mx, cfg)?;
    Ok(([(mx.m / x.br) * (mx.n / x.bc), 1, 1], [x.t, 1, 1]))
}

/// 2 * m * k * n.
pub fn operations(mx: &Matrices) -> u64 {
    2 * mx.m as u64 * mx.k as u64 * mx.n as u64
}

/// Shared memory of a block: 16 bytes, then two buffers of 4 * (BR * depth + depth * BC) bytes.
pub fn shared_bytes(mx: &Matrices, cfg: &Config) -> Result<u32, Error> {
    let x = dims(mx, cfg)?;
    Ok(16 + 2 * 4 * (x.br * x.d + x.d * x.bc))
}

// The first register of a thread's loaded chunks of the next tile (4 a chunk). After them come
// the a values of a group (step s, row i at AREG + s * rows + i), the b values (step s, column c
// at BREG + s * cols + c) and the accumulators (row i, column c at ACC + i * cols + c).
const CHUNK: u32 = 24;

/// The kernel. Registers: R0 the thread's index t; R1 the tile counter; R4:R5 its A pointer in
/// the card's memory, R6:R7 its B pointer; R8:R9 its C address; R10 the block of C; R11 r0;
/// R12 c0; R13, R19 scratch; R14, R15 the group's a and b pointers in shared memory; R16 the
/// group counter; R17, R18 the thread's a and b places in buffer 0; R20, R21 where its chunks
/// of A and B go in buffer 0, R22, R23 in the buffer being filled; R24.. the chunks, then the
/// a values, the b values and the accumulators, each lot right after the one before. P0: loop compares; P2: a next tile
/// exists.
pub fn build(mx: &Matrices, cfg: &Config) -> Result<Built, Error> {
    let x = dims(mx, cfg)?;
    let enc = |e: sm70::Error| Error::Encode(format!("{e}"));
    let o = |e: sm70ops::Error| Error::Encode(format!("{e}"));
    let f = |e: sm70fp::Error| Error::Encode(format!("{e}"));
    let b = |e: sm70bits::Error| Error::Encode(format!("{e}"));
    let Matrices { a, b: bm, c, m, k, n } = *mx;
    let (m6, k6, n6) = (m as u64, k as u64, n as u64);
    for (what, at, bytes) in [("a", a, 4 * m6 * k6), ("b", bm, 4 * k6 * n6), ("c", c, 4 * m6 * n6)] {
        if at % 16 != 0 || (at & 0xFFFF_FFFF) + bytes > 1 << 32 {
            return Err(Error::Address { what, at });
        }
    }
    if k % 4 != 0 || n % 4 != 0 {
        return Err(Error::Shape { what: "k and n", size: k.max(n), multiple: 4 });
    }
    for (what, offset) in [
        ("a load", 4 * k6 * x.sa as u64 * (x.ca as u64 - 1)),
        ("b load", 4 * n6 * x.sb as u64 * (x.cb as u64 - 1)),
        ("c store", 4 * (n6 * (x.rows as u64 - 1) + x.cols as u64 - 1)),
        ("shared", 4 * (x.br as u64 * x.d as u64 + x.d as u64 * x.bc as u64) + 64),
    ] {
        if offset > 0x7F_FFFF {
            return Err(Error::Offset { what, offset });
        }
    }
    let areg = CHUNK + 4 * (x.ca + x.cb);
    let breg = areg + x.rows * x.g;
    let acc0 = breg + x.cols * x.g;
    let acc_top = acc0 + x.rows * x.cols - 1;
    // With the timing: seven stage sums and three registers of its own, above the accumulators.
    let highest = if cfg.timed.is_some() { acc_top + 10 } else { acc_top };
    if highest > 250 {
        return Err(Error::Registers { highest });
    }
    let stage = |s: u32| (acc_top + 1 + s) as u8;
    let clock = crate::stagetime::Regs { now: (acc_top + 8) as u8, tmp: (acc_top + 9) as u8, minus_last: (acc_top + 10) as u8 };
    let timed = cfg.timed.is_some();
    let end = |l: &mut Vec<Inst>, s: u32| -> Result<(), Error> {
        if timed {
            crate::stagetime::end(l, clock, stage(s)).map_err(|e| Error::Encode(format!("{e}")))?;
        }
        Ok(())
    };
    #[allow(non_snake_case)]
    let (AREG, BREG, ACC) = (areg, breg, acc0);
    let aoff = 4 * x.br * x.d;
    let buf = 4 * (x.br * x.d + x.d * x.bc);
    let lg = |v: u32| v.trailing_zeros() as u8;
    let [w0, _] = cfg.threads;
    let mut l: Vec<Inst> = Vec::new();
    // The chunks of a tile asked from the card's memory: A first, then B; the pointers move on a tile.
    let ask = |l: &mut Vec<Inst>| -> Result<(), Error> {
        for i in 0..x.ca {
            l.push(sm70bits::load_global((CHUNK + 4 * i) as u8, 4, (4 * k * x.sa * i) as i32, 4).map_err(b)?);
        }
        for i in 0..x.cb {
            l.push(sm70bits::load_global((CHUNK + 4 * (x.ca + i)) as u8, 6, (4 * n * x.sb * i) as i32, 4).map_err(b)?);
        }
        l.push(sm70ops::iadd3_imm(4, 4, 4 * x.d).map_err(o)?);
        l.push(sm70ops::iadd3_imm(6, 6, (4 * x.d).wrapping_mul(n)).map_err(o)?);
        Ok(())
    };
    // The chunks stored into the buffer whose A and B places are in R22 and R23.
    let put = |l: &mut Vec<Inst>| -> Result<(), Error> {
        for i in 0..x.ca {
            for w in 0..4 {
                l.push(sm70::nop());
                l.push(sm70bits::store_shared_32(Some(22), (CHUNK + 4 * i + w) as u8, (4 * x.br * w + 4 * x.sa * i) as i32).map_err(b)?);
            }
        }
        for i in 0..x.cb {
            for w in 0..4 {
                l.push(sm70::nop());
                l.push(sm70bits::store_shared_32(Some(23), (CHUNK + 4 * (x.ca + i) + w) as u8, (4 * x.bc * x.sb * i + 4 * w) as i32).map_err(b)?);
            }
        }
        Ok(())
    };
    if timed {
        for s in 0..7 {
            l.push(sm70::mov_imm(stage(s), 0).map_err(enc)?);
        }
        crate::stagetime::start(&mut l, clock).map_err(|e| Error::Encode(format!("{e}")))?;
    }
    l.push(sm70ops::s2r(0, sm70ops::SV_TID_X).map_err(o)?);
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(o)?);
    // The block of C: column block = item mod nb, row block = item / nb.
    l.push(sm70bits::lop_imm(13, 10, x.nb - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 10, lg(x.nb), false).map_err(b)?);
    l.push(sm70ops::shl_imm(11, 19, lg(x.br)).map_err(o)?);
    l.push(sm70ops::shl_imm(12, 13, lg(x.bc)).map_err(o)?);
    // The A pointer: a[r0 + (t >> lg d4)][4 * (t mod d4)], and where its chunks go (transposed).
    l.push(sm70bits::lop_imm(13, 0, x.d4 - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 0, lg(x.d4), false).map_err(b)?);
    let k4 = k.wrapping_mul(4);
    l.push(sm70::mov_imm(4, a as u32).map_err(enc)?);
    l.push(sm70fp::imad_imm(4, 11, k4, 4).map_err(f)?);
    l.push(sm70fp::imad_imm(4, 19, k4, 4).map_err(f)?);
    l.push(sm70fp::imad_imm(4, 13, 16, 4).map_err(f)?);
    l.push(sm70::mov_imm(5, (a >> 32) as u32).map_err(enc)?);
    l.push(sm70::mov_imm(20, 16).map_err(enc)?);
    l.push(sm70fp::imad_imm(20, 13, 16 * x.br, 20).map_err(f)?);
    l.push(sm70fp::imad_imm(20, 19, 4, 20).map_err(f)?);
    // The B pointer: b[t >> lg c4][c0 + 4 * (t mod c4)], and where its chunks go.
    l.push(sm70bits::lop_imm(13, 0, x.c4 - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 0, lg(x.c4), false).map_err(b)?);
    l.push(sm70::mov_imm(6, bm as u32).map_err(enc)?);
    l.push(sm70fp::imad_imm(6, 12, 4, 6).map_err(f)?);
    l.push(sm70fp::imad_imm(6, 13, 16, 6).map_err(f)?);
    l.push(sm70fp::imad_imm(6, 19, n.wrapping_mul(4), 6).map_err(f)?);
    l.push(sm70::mov_imm(7, (bm >> 32) as u32).map_err(enc)?);
    l.push(sm70::mov_imm(21, 16 + aoff).map_err(enc)?);
    l.push(sm70fp::imad_imm(21, 13, 16, 21).map_err(f)?);
    l.push(sm70fp::imad_imm(21, 19, 4 * x.bc, 21).map_err(f)?);
    // The thread's tile: wx = t mod threads[0], wy = t / threads[0]; its places in buffer 0 and its C address.
    l.push(sm70bits::lop_imm(13, 0, w0 - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 0, lg(w0), false).map_err(b)?);
    l.push(sm70::mov_imm(17, 16).map_err(enc)?);
    l.push(sm70fp::imad_imm(17, 19, 4 * x.rows, 17).map_err(f)?);
    l.push(sm70::mov_imm(18, 16 + aoff).map_err(enc)?);
    l.push(sm70fp::imad_imm(18, 13, 4 * x.cols, 18).map_err(f)?);
    l.push(sm70::mov_imm(8, c as u32).map_err(enc)?);
    l.push(sm70fp::imad_imm(8, 11, n.wrapping_mul(4), 8).map_err(f)?);
    l.push(sm70fp::imad_imm(8, 19, (4 * x.rows).wrapping_mul(n), 8).map_err(f)?);
    l.push(sm70fp::imad_imm(8, 12, 4, 8).map_err(f)?);
    l.push(sm70fp::imad_imm(8, 13, 4 * x.cols, 8).map_err(f)?);
    l.push(sm70::mov_imm(9, (c >> 32) as u32).map_err(enc)?);
    for r in 0..x.rows * x.cols {
        l.push(sm70::mov_imm((ACC + r) as u8, 0).map_err(enc)?);
    }
    l.push(sm70::mov_imm(1, 0).map_err(enc)?);
    // Tile 0 into buffer 0.
    end(&mut l, 0)?;
    ask(&mut l)?;
    end(&mut l, 1)?;
    l.push(sm70ops::iadd3_imm(22, 20, 0).map_err(o)?);
    l.push(sm70ops::iadd3_imm(23, 21, 0).map_err(o)?);
    put(&mut l)?;
    end(&mut l, 4)?;
    l.push(sm70sync::bar());
    end(&mut l, 5)?;
    let tile_top = l.len();
    // A next tile? Then ask for this thread's share of it now.
    l.push(sm70ops::iadd3_imm(13, 1, 1).map_err(o)?);
    l.push(sm70ops::isetp_imm(2, Cmp::Lt, false, 13, x.tiles).map_err(o)?);
    let skip_ask = l.len();
    l.push(sm70::nop());
    ask(&mut l)?;
    end(&mut l, 1)?;
    let after_ask = l.len();
    // The tile: the groups, from buffer kt mod 2.
    l.push(sm70bits::lop_imm(19, 1, 1, Logic::And).map_err(b)?);
    l.push(sm70fp::imad_imm(14, 19, buf, 17).map_err(f)?);
    l.push(sm70fp::imad_imm(15, 19, buf, 18).map_err(f)?);
    l.push(sm70::mov_imm(16, 0).map_err(enc)?);
    let group_top = l.len();
    for s in 0..x.g {
        for q in 0..x.rows / 4 {
            l.push(sm70bits::load_shared((AREG + s * x.rows + 4 * q) as u8, Some(14), (4 * x.br * s + 16 * q) as i32, 4).map_err(b)?);
        }
        for q in 0..x.cols / 4 {
            l.push(sm70bits::load_shared((BREG + s * x.cols + 4 * q) as u8, Some(15), (4 * x.bc * s + 16 * q) as i32, 4).map_err(b)?);
        }
    }
    end(&mut l, 2)?;
    // The run of multiply-adds on registers: step by step, so that every element's sum runs in the order of j.
    for s in 0..x.g {
        for i in 0..x.rows {
            for cc in 0..x.cols {
                let r = (ACC + i * x.cols + cc) as u8;
                l.push(sm70fp::ffma(r, (AREG + s * x.rows + i) as u8, (BREG + s * x.cols + cc) as u8, r).map_err(f)?);
            }
        }
    }
    end(&mut l, 3)?;
    l.push(sm70ops::iadd3_imm(14, 14, 4 * x.br * x.g).map_err(o)?);
    l.push(sm70ops::iadd3_imm(15, 15, 4 * x.bc * x.g).map_err(o)?);
    l.push(sm70ops::iadd3_imm(16, 16, 1).map_err(o)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 16, x.d / x.g).map_err(o)?);
    l.push(sm70ops::bra(16 * (group_top as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    let group_instructions = (l.len() - group_top) as u32;
    // The next tile's chunks into the other buffer.
    let skip_put = l.len();
    l.push(sm70::nop());
    l.push(sm70bits::lop_imm(19, 13, 1, Logic::And).map_err(b)?);
    l.push(sm70fp::imad_imm(22, 19, buf, 20).map_err(f)?);
    l.push(sm70fp::imad_imm(23, 19, buf, 21).map_err(f)?);
    put(&mut l)?;
    end(&mut l, 4)?;
    let after_put = l.len();
    l.push(sm70sync::bar());
    end(&mut l, 5)?;
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(o)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, x.tiles).map_err(o)?);
    l.push(sm70ops::bra(16 * (tile_top as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    for i in 0..x.rows {
        for cc in 0..x.cols {
            l.push(sm70::nop());
            l.push(sm70::store_global_32(8, (ACC + i * x.cols + cc) as u8, (4 * (n * i + cc)) as i32).map_err(enc)?);
        }
    }
    if let Some(stats) = cfg.timed {
        end(&mut l, 6)?;
        // Thread 0 of the block stores the seven sums; the others go past.
        l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 0, 1).map_err(o)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(sm70::mov_imm(2, stats as u32).map_err(enc)?);
        l.push(sm70fp::imad_imm(2, 10, 28, 2).map_err(f)?);
        l.push(sm70::mov_imm(3, (stats >> 32) as u32).map_err(enc)?);
        for s in 0..7 {
            l.push(sm70::nop());
            l.push(sm70::store_global_32(2, stage(s), 4 * s as i32).map_err(enc)?);
        }
        let after = l.len();
        l[skip] = sm70ops::bra(16 * (after as i32 - skip as i32 - 1), Some((1, false))).map_err(o)?;
    }
    l.push(sm70::exit());
    l[skip_ask] = sm70ops::bra(16 * (after_ask as i32 - skip_ask as i32 - 1), Some((2, true))).map_err(o)?;
    l[skip_put] = sm70ops::bra(16 * (after_put as i32 - skip_put as i32 - 1), Some((2, true))).map_err(o)?;
    crate::sm70timed::apply(&mut l).map_err(|e| Error::Encode(format!("scheduling: {e}")))?;
    sm70sync::finish(&mut l).map_err(|e| Error::Encode(format!("the barrier's scheduling: {e}")))?;
    Ok(Built { words: l.concat(), registers: highest + 1 + sm70::RESERVED_GPRS, shared_bytes: 16 + 2 * buf, barriers: 1, group_instructions, group_multiply_adds: x.rows * x.cols * x.g })
}
