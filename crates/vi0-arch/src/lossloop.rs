//! The LOSSLESS gladiators (`crate::lossless`: BF16 weights, sign and mantissa kept, the exponent
//! Huffman-coded) feeding the 4-chain loop of multiply-adds on registers, with the feeding fix:
//!
//! - DECODED ONCE A TILE, NEVER A MULTIPLY: a tile is one SEGMENT of `seg` weights; it is decoded
//!   16 weights at a time into 16 registers, and each 16 is then used `rounds` times by
//!   multiply-adds on registers only.
//! - THE DECODE TABLE IN SHARED MEMORY, built once a block: the 4096-entry table is copied from
//!   the card's memory into the block's shared memory (each of the block's threads copies its
//!   share), then one barrier. Every lookup after that is a shared load.
//! - INDEPENDENT SEGMENTS WITH STORED START OFFSETS: every segment starts at a word of the stream
//!   (`crate::lossless`' rows, here each `seg` weights long), so any thread decodes any segment
//!   without the ones before it.
//! - 32-BIT ALIGNED LOADS of the stream (the 64-bit one raised "Misaligned Address", run 39).
//!
//! The decode of one weight is exactly the steps of `crate::lossless::decode_row`.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};

/// The first of the 16 registers a group's decoded weights go to (a multiple of 4).
pub const WEIGHTS: u8 = 32;

/// Where the coded matrix lies (addresses in the channel's address space).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coded {
    /// The exponents' bit stream, `stream_words` 32-bit words.
    pub stream: u64,
    pub stream_words: u32,
    /// A segment's first word in the stream: one 32-bit word a segment.
    pub offsets: u64,
    /// The 4096-word decode table.
    pub table: u64,
    /// The sign-and-mantissa bytes, one a weight, segment after segment.
    pub plane: u64,
}

/// How the loop kernel is shaped.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub out: u64,
    pub coded: Coded,
    /// Segments the threads go around in: a power of two.
    pub span: u32,
    /// Weights a segment: 16, 32, 64 or 128.
    pub seg: u32,
    pub grid: [u32; 2],
    /// Threads of a block in x and y; the block must have 256, 512 or 1024 threads.
    pub block: [u32; 2],
    /// Tiles (segments) a thread decodes; each 16 of a segment's weights is used `rounds` times.
    pub tiles: u32,
    pub rounds: u32,
    pub add: f32,
    /// Stage timing as `crate::fedloop`: thread 0 of each block stores four sums at `address + 16 * block`.
    pub timed: Option<u64>,
}

/// The stages of the timing.
pub const STAGES: [&str; 4] = ["setup (the thread's number, the table copied into shared memory)", "FEEDING (a segment's offset and bytes loaded and its weights decoded)", "the multiply-adds on registers", "the result summed and stored"];

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Shape(String),
    Encode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(s) => write!(f, "{s}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

pub fn threads(shape: &Shape) -> u64 {
    shape.grid[0] as u64 * shape.grid[1] as u64 * shape.block[0] as u64 * shape.block[1] as u64
}

/// Two operations a multiply-add.
pub fn operations(shape: &Shape) -> u64 {
    threads(shape) * shape.tiles as u64 * shape.seg as u64 * shape.rounds as u64 * 2
}

/// The segment thread `thread` decodes for tile `tile`.
pub fn segment(shape: &Shape, thread: u64, tile: u32) -> u32 {
    (thread as u32).wrapping_add(tile) & (shape.span - 1)
}

/// The word thread `thread` must store, from the UNCOMPRESSED weights of each segment (`weights`
/// gives a segment's `seg` BF16 weights): the four chains start at 1.0; for each tile, group by
/// group of 16, `rounds` times, weight p of the segment into chain p mod 4; the chains summed as
/// (acc0 + acc1) + (acc2 + acc3).
pub fn expected(shape: &Shape, thread: u64, weights: &dyn Fn(u32) -> Vec<u16>, fma: &dyn Fn(f32, f32, f32) -> f32) -> u32 {
    let mut acc = [1.0f32; 4];
    for tile in 0..shape.tiles {
        let w = weights(segment(shape, thread, tile));
        for g in 0..(shape.seg / 16) as usize {
            for _ in 0..shape.rounds {
                for p in 16 * g..16 * g + 16 {
                    acc[p % 4] = fma(acc[p % 4], f32::from_bits((w[p] as u32) << 16), shape.add);
                }
            }
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])).to_bits()
}

/// What `build` gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
    pub barriers: u8,
}

pub(crate) fn e<E: fmt::Display>(x: E) -> Error {
    Error::Encode(format!("{x}"))
}

/// The decode of 16 weights into R32..R47, the steps of `crate::lossless::decode_row` for each:
/// R20..R23 hold the group's 16 sign-and-mantissa bytes; R24 the low half of the segment's first
/// stream word's address, R5 the stream's high half; R26 the bit position (it goes on from group
/// to group of a segment); R4 the address of the two stream words; R27, R28 the words; R29 to R31
/// scratch. The decode table lies at byte 0 of shared memory. 21 or 22 instructions a weight.
pub fn decode_group(l: &mut Vec<Inst>) -> Result<(), Error> {
    for p in 0..16u32 {
        let (wd, sh) = (20 + (p / 4) as u8, 8 * (p % 4));
        let r = WEIGHTS + p as u8;
        l.push(sm70bits::shr_imm(30, 26, 5, false).map_err(e)?);
        l.push(sm70ops::shl_imm(30, 30, 2).map_err(e)?);
        l.push(sm70ops::iadd3(4, 24, 30).map_err(e)?);
        l.push(sm70ops::load_global_32(27, 4, 0).map_err(e)?);
        l.push(sm70ops::load_global_32(28, 4, 4).map_err(e)?);
        l.push(sm70bits::lop_imm(29, 26, 31, Logic::And).map_err(e)?);
        l.push(sm70bits::funnel_right(30, 27, 29, 28).map_err(e)?);
        l.push(sm70bits::lop_imm(30, 30, 0xFFF, Logic::And).map_err(e)?);
        l.push(sm70ops::shl_imm(30, 30, 2).map_err(e)?);
        l.push(sm70bits::load_shared_32(31, Some(30), 0).map_err(e)?);
        l.push(sm70bits::shr_imm(29, 31, 8, false).map_err(e)?);
        l.push(sm70ops::iadd3(26, 26, 29).map_err(e)?);
        l.push(sm70bits::lop_imm(31, 31, 0xFF, Logic::And).map_err(e)?);
        l.push(sm70ops::shl_imm(31, 31, 23).map_err(e)?);
        let src = if sh == 0 {
            wd
        } else {
            l.push(sm70bits::shr_imm(29, wd, sh as u8, false).map_err(e)?);
            29
        };
        l.push(sm70bits::lop_imm(r, src, 0x7F, Logic::And).map_err(e)?);
        l.push(sm70ops::shl_imm(r, r, 16).map_err(e)?);
        l.push(sm70ops::shl_imm(29, src, 24).map_err(e)?);
        l.push(sm70bits::lop_imm(29, 29, 0x8000_0000, Logic::And).map_err(e)?);
        l.push(sm70bits::lop(r, r, 29, Logic::Or).map_err(e)?);
        l.push(sm70bits::lop(r, r, 31, Logic::Or).map_err(e)?);
    }
    Ok(())
}

/// The table copied into shared memory by the block's `per_block` threads (R11 = the thread's
/// index in its block), then a barrier. Uses R4, R5, R13 and R32..R47.
pub fn copy_table(l: &mut Vec<Inst>, table: u64, per_block: u32) -> Result<(), Error> {
    let each = crate::lossless::TABLE_WORDS as u32 / per_block;
    l.push(sm70::mov_imm(4, table as u32).map_err(e)?);
    l.push(sm70fp::imad_imm(4, 11, 4, 4).map_err(e)?);
    l.push(sm70::mov_imm(5, (table >> 32) as u32).map_err(e)?);
    l.push(sm70ops::shl_imm(13, 11, 2).map_err(e)?);
    for i in 0..each {
        l.push(sm70ops::load_global_32(WEIGHTS + i as u8, 4, (4 * per_block * i) as i32).map_err(e)?);
    }
    for i in 0..each {
        l.push(sm70::nop());
        l.push(sm70bits::store_shared_32(Some(13), WEIGHTS + i as u8, (4 * per_block * i) as i32).map_err(e)?);
    }
    l.push(crate::sm70sync::bar());
    Ok(())
}

pub(crate) fn check(what: &str, at: u64, bytes: u64, align: u64) -> Result<(), Error> {
    if at % align != 0 || (at & 0xFFFF_FFFF) + bytes > 1 << 32 {
        return Err(Error::Shape(format!("{what} at {at:#x} ({bytes} bytes) is not a multiple of {align} or passes a 4 GiB boundary")));
    }
    Ok(())
}

/// The kernel. Registers: R0 the round counter, R1 the tile counter, R2:R3 the result's address,
/// R4:R5 a load's address, R6 R16 R17 R18 the chains, R7 the group counter, R8 the addend, R9 the thread's number, R10
/// four times it, R11 the thread's index in its block, R12 the plane's low half, R13 the group's bytes, R14
/// the segment, R15 the stream's low half, R19 the offsets' low half, R20..R31 the decode (see
/// `decode_group`), R32..R47 the weights, R48..R54 the timing.
pub fn build(shape: &Shape) -> Result<Built, Error> {
    let (g, b) = (shape.grid, shape.block);
    let per_block = b[0] * b[1];
    if !matches!(per_block, 256 | 512 | 1024) || g[0] == 0 || g[1] == 0 || threads(shape) > 1 << 30 {
        return Err(Error::Shape(format!("a grid of {g:?} blocks of {b:?} threads: a block must have 256, 512 or 1024 threads")));
    }
    if !matches!(shape.seg, 16 | 32 | 64 | 128) || shape.tiles == 0 || shape.rounds == 0 || shape.span == 0 || !shape.span.is_power_of_two() {
        return Err(Error::Shape(format!("segments of {} weights, {} tiles, {} rounds, a span of {}: the segment must be 16, 32, 64 or 128 weights, the span a power of two, the counts at least 1", shape.seg, shape.tiles, shape.rounds, shape.span)));
    }
    let c = shape.coded;
    check("the result", shape.out, 4 * threads(shape), 4)?;
    check("the stream", c.stream, 4 * c.stream_words as u64 + 8, 4)?;
    check("the offsets", c.offsets, 4 * shape.span as u64, 4)?;
    check("the table", c.table, 4 * crate::lossless::TABLE_WORDS as u64, 4)?;
    check("the plane", c.plane, shape.seg as u64 * shape.span as u64, 16)?;
    let acc = |k: u32| if k == 0 { 6u8 } else { 15 + k as u8 };
    let timed = shape.timed.is_some();
    let stage = |k: u32| (48 + k) as u8;
    let clock = crate::stagetime::Regs { now: 52, tmp: 53, minus_last: 54 };
    let end = |l: &mut Vec<Inst>, k: u32| -> Result<(), Error> {
        if timed {
            crate::stagetime::end(l, clock, stage(k)).map_err(e)?;
        }
        Ok(())
    };
    let mut l: Vec<Inst> = Vec::new();
    if timed {
        for k in 0..4 {
            l.push(sm70::mov_imm(stage(k), 0).map_err(e)?);
        }
        crate::stagetime::start(&mut l, clock).map_err(e)?;
    }
    // The thread's number, as `crate::fedloop`.
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(e)?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(e)?);
    l.push(sm70fp::imad_imm(10, 11, g[0], 10).map_err(e)?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(e)?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(e)?);
    l.push(sm70fp::imad_imm(11, 13, b[0], 11).map_err(e)?);
    l.push(sm70fp::imad_imm(10, 10, per_block, 11).map_err(e)?);
    l.push(sm70ops::iadd3_imm(9, 10, 0).map_err(e)?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(e)?);
    l.push(sm70::mov_imm(8, shape.add.to_bits()).map_err(e)?);
    for k in 0..4 {
        l.push(sm70::mov_imm(acc(k), 1.0f32.to_bits()).map_err(e)?);
    }
    copy_table(&mut l, c.table, per_block)?;
    l.push(sm70::mov_imm(12, c.plane as u32).map_err(e)?);
    l.push(sm70::mov_imm(15, c.stream as u32).map_err(e)?);
    l.push(sm70::mov_imm(19, c.offsets as u32).map_err(e)?);
    l.push(sm70::mov_imm(1, 0).map_err(e)?);
    end(&mut l, 0)?;
    let tile_top = l.len();
    // The segment, its first stream word's address, the bit position 0.
    l.push(sm70ops::iadd3(14, 9, 1).map_err(e)?);
    l.push(sm70bits::lop_imm(14, 14, shape.span - 1, Logic::And).map_err(e)?);
    l.push(sm70fp::imad_imm(4, 14, 4, 19).map_err(e)?);
    l.push(sm70::mov_imm(5, (c.offsets >> 32) as u32).map_err(e)?);
    l.push(sm70ops::load_global_32(24, 4, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 24, 4, 15).map_err(e)?);
    l.push(sm70::mov_imm(26, 0).map_err(e)?);
    // The groups of the segment, a loop (R7 counts them; R13 points at the group's 16 bytes).
    l.push(sm70fp::imad_imm(13, 14, shape.seg, 12).map_err(e)?);
    l.push(sm70::mov_imm(7, 0).map_err(e)?);
    let group_top = l.len();
    l.push(sm70ops::iadd3_imm(4, 13, 0).map_err(e)?);
    l.push(sm70::mov_imm(5, (c.plane >> 32) as u32).map_err(e)?);
    l.push(sm70bits::load_global(20, 4, 0, 4).map_err(e)?);
    l.push(sm70::mov_imm(5, (c.stream >> 32) as u32).map_err(e)?);
    decode_group(&mut l)?;
    l.push(sm70ops::iadd3_imm(13, 13, 16).map_err(e)?);
    l.push(sm70::mov_imm(0, 0).map_err(e)?);
    end(&mut l, 1)?;
    let round_top = l.len();
    for p in 0..16u32 {
        let r = acc(p % 4);
        l.push(sm70fp::ffma(r, r, WEIGHTS + p as u8, 8).map_err(e)?);
    }
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, shape.rounds).map_err(e)?);
    let back = -16 * (l.len() as i32 + 1 - round_top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(e)?);
    end(&mut l, 2)?;
    l.push(sm70ops::iadd3_imm(7, 7, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 7, shape.seg / 16).map_err(e)?);
    let back = -16 * (l.len() as i32 + 1 - group_top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(e)?);
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, shape.tiles).map_err(e)?);
    let back = -16 * (l.len() as i32 + 1 - tile_top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(e)?);
    l.push(sm70fp::fadd(6, 6, acc(1)).map_err(e)?);
    l.push(sm70fp::fadd(acc(2), acc(2), acc(3)).map_err(e)?);
    l.push(sm70fp::fadd(6, 6, acc(2)).map_err(e)?);
    l.push(sm70::mov_imm(2, shape.out as u32).map_err(e)?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(e)?);
    l.push(sm70::mov_imm(3, (shape.out >> 32) as u32).map_err(e)?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, 6, 0).map_err(e)?);
    if let Some(stats) = shape.timed {
        end(&mut l, 3)?;
        l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 11, 1).map_err(e)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(sm70bits::shr_imm(13, 9, per_block.trailing_zeros() as u8, false).map_err(e)?);
        l.push(sm70::mov_imm(2, stats as u32).map_err(e)?);
        l.push(sm70fp::imad_imm(2, 13, 16, 2).map_err(e)?);
        l.push(sm70::mov_imm(3, (stats >> 32) as u32).map_err(e)?);
        for k in 0..4 {
            l.push(sm70::nop());
            l.push(sm70::store_global_32(2, stage(k), 4 * k as i32).map_err(e)?);
        }
        let after = l.len();
        l[skip] = sm70ops::bra(16 * (after as i32 - skip as i32 - 1), Some((1, false))).map_err(e)?;
    }
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|x| Error::Encode(format!("scheduling: {x}")))?;
    crate::sm70sync::finish(&mut l).map_err(e)?;
    let highest = if timed { 54 } else { 47 };
    Ok(Built { words: l.concat(), registers: highest + 1 + sm70::RESERVED_GPRS, shared_bytes: 4 * crate::lossless::TABLE_WORDS as u32, barriers: 1 })
}
