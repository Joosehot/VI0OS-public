//! Bit-exact Tensor Cores, the INT8 method (docs/TENSOR.md): the SM89 instructions the INT8
//! matrix product needs, beyond `sm80async`'s copies.
//!
//! Every field is read from ptxas 12.4 (`ptxas -arch=sm_89`, read back with `nvdisasm -hex`), on
//! our probe `docs/ref/imma_probe.ptx` (2026-12-01). Bit n is bit n % 32 of word n / 32. The test
//! `tests/exacttc.rs` writes ptxas's words back bit for bit.
//!
//! - `IMMA.16832.S8.S8 R4, R4.ROW, R8.COL, R12` = 0x0000000804047237 / 0x004fde0000405c0c
//!   (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32):
//!   - opcode 0..12 = 0x237, predicate 12..16 (7 = PT);
//!   - D 16..24, A 24..32, B 32..40, C 64..72;
//!   - bits 72..96 = 0x405c (bits 74, 75, 76, 78 and 86), the same in all three IMMAs of the
//!     probe: the shape and types. Which bit means what is not known; they are copied as one value;
//!   - `.SAT` (mma ... .satfinite) sets bit 82.
//!   The registers ptxas gave are D, A and C at multiples of 4 and B at a multiple of 2. These
//!   alignments are kept here; whether the card needs them was not tested.
//! - `LDSM.16.M88.4 R16, [RZ]` = 0x00000000ff10783b / 0x000e220000000200 and
//!   `LDSM.16.M88.2 R10, [0x200]` = 0x00020000ff0a783b / 0x000fe80000000100
//!   (ldmatrix.sync.aligned.m8n8.x4 / .x2 .shared.b16):
//!   - opcode 0..12 = 0x83b, predicate 12..16;
//!   - D 16..24, address register 24..32 (RZ = 255 here);
//!   - offset from bit 40 (0x200 is 0x00020000 in word 1);
//!   - bits 72..74 = 2 for .x4 and 1 for .x2. UNVERIFIED: .x1 = 0 (not in the probe; not offered here).
//!
//! The scheduling word (word 3) is given by the caller; the tests pass ptxas's.
//!
//! Run on the card (T3, tools/tcprobe, 2026-12-01): one warp, one IMMA of this encoder with
//! D = R16, A = R4, B = R8, C = R12. D equals the CPU's A B + C by the PTX ISA's m16n8k32 .s8
//! fragment layout (written out in tools/tcprobe), all 128 words, 21 of 21 runs with different
//! inputs. The IMMA there had 4 NOPs of delay 15 after it; its real latency is not known yet.

use crate::sm70::Inst;
use core::fmt;

pub const IMMA_OPCODE: u32 = 0x237;
pub const LDSM_OPCODE: u32 = 0x83b;
/// IMMA.16832.S8.S8: word 2's bits above C (bits 72..96), as ptxas writes them.
pub const IMMA_16832_S8: u32 = 0x0040_5c00;
/// IMMA.16864.S4.S4 (mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32): word 2's bits 72..96, from
/// ptxas 12.4 on our probe docs/ref/imma4_probe.ptx (.sass): 0x0000000804047237 / 0x004fde000078540c.
/// Every other field is the S8 form's (the probe's three IMMAs differ from imma_probe's only here).
pub const IMMA_16864_S4: u32 = 0x0078_5400;
/// IMMA's .SAT bit in word 2 (bit 82).
pub const IMMA_SAT: u32 = 1 << 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    Aligned { field: &'static str, reg: u8, by: u8 },
    Count { count: u8 },
    Offset { offset: i32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} does not fit"),
            Error::Aligned { field, reg, by } => write!(f, "{field} register R{reg} is not at a multiple of {by} (ptxas's alignment)"),
            Error::Count { count } => write!(f, "LDSM .x{count}: only .x2 and .x4 are known (from ptxas)"),
            Error::Offset { offset } => write!(f, "LDSM offset {offset}: 0 to 0xFFFF and a multiple of 16 here"),
        }
    }
}

fn group(field: &'static str, r: u8, by: u8) -> Result<u32, Error> {
    if r as u32 + by as u32 > 255 {
        return Err(Error::Register { field, reg: r });
    }
    if r % by != 0 {
        return Err(Error::Aligned { field, reg: r, by });
    }
    Ok(r as u32)
}

/// IMMA.16832.S8.S8 d, a.ROW, b.COL, c (.SAT if `sat`): d[0..4] = a[0..4] x b[0..2] + c[0..4] for one
/// warp's 16 x 8 x 32 tile, int8 x int8 into int32.
pub fn imma_16832_s8(d: u8, a: u8, b: u8, c: u8, sat: bool, sched: u32) -> Result<Inst, Error> {
    let (d, a, b, c) = (group("D", d, 4)?, group("A", a, 4)?, group("B", b, 2)?, group("C", c, 4)?);
    Ok([
        IMMA_OPCODE | 7 << 12 | d << 16 | a << 24,
        b,
        c | IMMA_16832_S8 | if sat { IMMA_SAT } else { 0 },
        sched,
    ])
}

/// IMMA.16864.S4.S4 d, a.ROW, b.COL, c: the 16 x 8 x 64 int4 tile. Its fragments hold 8 int4 a
/// register in the same bytes as m16n8k32's 4 int8 (PTX ISA, mma.m16n8k64 .s4 fragment layout:
/// element 8t + i of a row in register nibble i, int8's 4t + i in byte i), so the same LDSMs load it.
pub fn imma_16864_s4(d: u8, a: u8, b: u8, c: u8, sat: bool, sched: u32) -> Result<Inst, Error> {
    let mut x = imma_16832_s8(d, a, b, c, sat, sched)?;
    x[2] = (x[2] & !IMMA_16832_S8) | IMMA_16864_S4;
    Ok(x)
}

/// LDSM.16.M88.{2,4} d, [addr + offset]: ldmatrix of 2 or 4 8 x 8 matrices of 16-bit words from
/// shared memory. `addr` = 255 is RZ.
pub fn ldsm_m88(count: u8, d: u8, addr: u8, offset: i32, sched: u32) -> Result<Inst, Error> {
    let field = match count {
        2 => 1,
        4 => 2,
        _ => return Err(Error::Count { count }),
    };
    let d = group("D", d, count)?;
    if !(0..=0xFFFF).contains(&offset) || offset % 16 != 0 {
        return Err(Error::Offset { offset });
    }
    Ok([LDSM_OPCODE | 7 << 12 | d << 16 | (addr as u32) << 24, (offset as u32) << 8, field << 8, sched])
}

// ───────────── T4: the first INT8 matrix product (one modulus) ─────────────

use crate::sm70sched::Deps;
use crate::{sm70, sm70bits, sm70fp, sm70ops, sm70sched};
use alloc::{format, string::String, vec::Vec};

/// T4's kernel, built for the addresses of its buffers (as `ccshape`):
/// C[m][n] (int32, row-major) = sum over k of A[m][k] Bt[n][k] (int8, both with k contiguous:
/// B is given transposed).
pub struct Gemm1 {
    pub words: Vec<u32>,
    pub registers: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

const BM: u32 = 128;
const BN: u32 = 64;

fn deps(inst: &mut Inst, d: Deps) {
    sm70sched::apply(inst, &d).expect("deps in range");
}

fn dd(delay: u8, wr: Option<u8>, rd: Option<u8>, wait: u8) -> Deps {
    Deps { delay, yld: false, wr_bar: wr, rd_bar: rd, wait_mask: wait, reuse_mask: 0 }
}

/// One buffer must not cross a 4 GB line: the kernel adds to the low word only (as ccshape).
fn window(what: &str, addr: u64, bytes: u64) -> Result<(), String> {
    if (addr & 0xFFFF_FFFF) + bytes > 1 << 32 {
        return Err(format!("{what} at {addr:#x} + {bytes} bytes crosses a 4 GB line"));
    }
    Ok(())
}

/// T4 version 1 (docs/TENSOR.md): 4 warps a block (2 x 2), block tile 128 x 64, warp tile
/// 64 x 32 = 4 x 4 IMMA tiles of 16 x 8, k step 32. The fragments come straight from global
/// memory, one 32-bit load a fragment word (the T3 layout: A word w of tile i = row g + 8 (w & 1)
/// + 16 i, columns 4t + 16 (w >> 1); B word w of tile j = column g + 8 j, rows 4t + 16 w), no
/// shared memory. Scheduling: the 24 loads set scoreboard 0 and read scoreboard 1; the first
/// IMMA waits on 0; the IMMAs have delay 15 (ptxas 12.4's for IMMA, docs/ref/imma_probe.sass); the
/// address adds wait on 1. UNVERIFIED: that delay 15 between IMMAs and the loop's length keep
/// the accumulators and the fragment registers safe (T3 had 4 NOPs after one IMMA).
pub fn gemm1(a: u64, bt: u64, c: u64, m: u32, n: u32, k: u32) -> Result<Gemm1, String> {
    if m % BM != 0 || n % BN != 0 || k % 32 != 0 || !(n / BN).is_power_of_two() {
        return Err(format!("m {m} a multiple of {BM}, n {n} of {BN} (n / {BN} a power of 2), k {k} of 32"));
    }
    window("A", a, m as u64 * k as u64)?;
    window("Bt", bt, n as u64 * k as u64)?;
    window("C", c, 4 * m as u64 * n as u64)?;
    let fe = |e: &dyn core::fmt::Debug| format!("{e:?}");
    let mut l: Vec<Inst> = Vec::new();
    macro_rules! p {
        ($x:expr) => {
            l.push($x.map_err(|e| fe(&e))?)
        };
    }
    let lg = |x: u32| x.trailing_zeros() as u8;
    // R0 thread, R10 block; R2 warp, R3 lane, R4 g, R5 t, R6 wm, R7 wn, R8 bm, R9 bn.
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X));
    p!(sm70ops::s2r(10, sm70ops::SV_CTAID_X));
    p!(sm70bits::shr_imm(2, 0, 5, false));
    p!(sm70bits::lop_imm(3, 0, 31, sm70bits::Logic::And));
    p!(sm70bits::shr_imm(4, 3, 2, false));
    p!(sm70bits::lop_imm(5, 3, 3, sm70bits::Logic::And));
    p!(sm70bits::shr_imm(6, 2, 1, false));
    p!(sm70bits::lop_imm(7, 2, 1, sm70bits::Logic::And));
    p!(sm70bits::shr_imm(8, 10, lg(n / BN), false));
    p!(sm70bits::lop_imm(9, 10, n / BN - 1, sm70bits::Logic::And));
    // R11 = the A row (bm 128 + wm 64 + g); R12 = the B row of Bt (bn 64 + wn 32 + g);
    // R13 = C's column (bn 64 + wn 32 + 2t).
    p!(sm70fp::imad_imm(11, 8, BM, 4));
    p!(sm70fp::imad_imm(11, 6, 64, 11));
    p!(sm70fp::imad_imm(12, 9, BN, 4));
    p!(sm70fp::imad_imm(12, 7, 32, 12));
    p!(sm70ops::shl_imm(14, 5, 1));
    p!(sm70fp::imad_imm(13, 9, BN, 14));
    p!(sm70fp::imad_imm(13, 7, 32, 13));
    // Pairs: A at R20, Bt at R22, C at R24.
    p!(sm70::mov_imm(20, a as u32));
    p!(sm70fp::imad_imm(20, 11, k, 20));
    p!(sm70fp::imad_imm(20, 5, 4, 20));
    p!(sm70::mov_imm(21, (a >> 32) as u32));
    p!(sm70::mov_imm(22, bt as u32));
    p!(sm70fp::imad_imm(22, 12, k, 22));
    p!(sm70fp::imad_imm(22, 5, 4, 22));
    p!(sm70::mov_imm(23, (bt >> 32) as u32));
    p!(sm70::mov_imm(24, c as u32));
    p!(sm70fp::imad_imm(24, 11, 4 * n, 24));
    p!(sm70fp::imad_imm(24, 13, 4, 24));
    p!(sm70::mov_imm(25, (c >> 32) as u32));
    p!(sm70::mov_imm(26, 0));
    let acc = |i: u32, j: u32| (64 + 16 * i + 4 * j) as u8;
    let fa = |i: u32| (32 + 4 * i) as u8;
    let fb = |j: u32| (48 + 2 * j) as u8;
    for r in 64..128u32 {
        p!(sm70::mov_imm(r as u8, 0));
    }
    // The set-up runs serially (as every kernel of VO's), then a NOP.
    let setup = l.len();
    let kinds: Vec<sm70sched::Kind> = (0..setup).map(|_| sm70sched::Kind::Fixed).collect();
    for (inst, d) in l.iter_mut().zip(sm70sched::serial(&kinds)) {
        deps(inst, d);
    }
    let mut nop = sm70::nop();
    deps(&mut nop, dd(15, None, None, 0x3F));
    l.push(nop);

    // The loop.
    let top = l.len();
    for i in 0..4u32 {
        for w in 0..4u32 {
            let off = i * 16 * k + (w & 1) * 8 * k + (w >> 1) * 16;
            let mut x = sm70ops::load_global_32(fa(i) + w as u8, 20, off as i32).map_err(|e| fe(&e))?;
            deps(&mut x, dd(2, Some(0), Some(1), 0));
            l.push(x);
        }
    }
    for j in 0..4u32 {
        for w in 0..2u32 {
            let off = j * 8 * k + w * 16;
            let mut x = sm70ops::load_global_32(fb(j) + w as u8, 22, off as i32).map_err(|e| fe(&e))?;
            deps(&mut x, dd(2, Some(0), Some(1), 0));
            l.push(x);
        }
    }
    let mut first = true;
    for i in 0..4u32 {
        for j in 0..4u32 {
            let x = imma_16832_s8(acc(i, j), fa(i), fb(j), acc(i, j), false, 0).map_err(|e| format!("{e}"))?;
            let mut x = x;
            deps(&mut x, dd(15, None, None, if first { 1 } else { 0 }));
            first = false;
            l.push(x);
        }
    }
    let mut x = sm70ops::iadd3_imm(20, 20, 32).map_err(|e| fe(&e))?;
    deps(&mut x, dd(6, None, None, 2));
    l.push(x);
    let mut x = sm70ops::iadd3_imm(22, 22, 32).map_err(|e| fe(&e))?;
    deps(&mut x, dd(6, None, None, 0));
    l.push(x);
    let mut x = sm70ops::iadd3_imm(26, 26, 1).map_err(|e| fe(&e))?;
    deps(&mut x, dd(6, None, None, 0));
    l.push(x);
    let mut x = sm70ops::isetp_imm(0, sm70ops::Cmp::Lt, false, 26, k / 32).map_err(|e| fe(&e))?;
    deps(&mut x, dd(13, None, None, 0));
    l.push(x);
    let here = (l.len() as i32 + 1) * 16;
    let mut x = sm70ops::bra(top as i32 * 16 - here, Some((0, false))).map_err(|e| fe(&e))?;
    deps(&mut x, dd(15, None, None, 0));
    l.push(x);

    // After the loop: NOPs, then the 64 stores, serially (a NOP before each, VO's rule).
    for _ in 0..4 {
        let mut x = sm70::nop();
        deps(&mut x, dd(15, None, None, 0x3F));
        l.push(x);
    }
    for i in 0..4u32 {
        for j in 0..4u32 {
            for w in 0..4u32 {
                let off = i * 16 * 4 * n + (w >> 1) * 8 * 4 * n + j * 8 * 4 + (w & 1) * 4;
                let mut x = sm70::nop();
                deps(&mut x, dd(15, None, None, 0x3F));
                l.push(x);
                let mut x = sm70::store_global_32(24, acc(i, j) + w as u8, off as i32).map_err(|e| fe(&e))?;
                deps(&mut x, dd(15, None, Some(1), 0x3F));
                l.push(x);
            }
        }
    }
    let mut x = sm70::exit();
    deps(&mut x, dd(15, None, None, 0x3F));
    l.push(x);
    Ok(Gemm1 {
        words: l.iter().flat_map(|i| i.iter().copied()).collect(),
        registers: 128 + sm70::RESERVED_GPRS,
        grid: [(m / BM) * (n / BN), 1, 1],
        block: [128, 1, 1],
    })
}

// ───────────── T5: the master's structure (gemm2) ─────────────

/// What gemm2 is built with; each field is one fix of T5 (docs/TENSOR.md), off by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct Opt2 {
    /// XOR swizzle of the 16-byte chunks of a 64-byte shared row by (row >> 1) & 3, so LDSM's
    /// 8 rows of a phase fall in 8 different 4-bank groups (CUTLASS's crosswise idea, BSD-3).
    pub swizzle: bool,
    /// Shared stages (T5 fix 3): 2 (0 means 2) or 4 (the master's four buffers; 96 KB, dynamic
    /// shared memory). The copies of tile t + stages - 1 are asked during tile t; at the start of
    /// tile t, DEPBAR.LE stages - 2. At the end, empty groups (LDGDEPBAR without copies) keep the
    /// count. UNVERIFIED: that an empty LDGDEPBAR closes an empty group (PTX ISA, cp.async.commit_group,
    /// says so for the PTX instruction; this probe's run is the test).
    pub stages: u32,
    /// Raster (T5 fix 4, the master's raster): gr block rows walk the block columns together,
    /// so the blocks on the card at once share their A rows and B columns in L2. 0 or 1 = row by
    /// row. bm = (b >> (lg gr + lg nb)) << lg gr | (b & (gr - 1)), bn = (b >> lg gr) & (nb - 1).
    pub raster: u32,
    /// Fragment double buffer (T5 fix 5): a tile's second k step's LDSMs go to a second register
    /// set (R204 .., scoreboard 3) and are asked before the first k step's IMMAs.
    pub fragbuf: bool,
    /// IMMA's scheduling delay (T5 fix 6): 0 means ptxas's 15. A shorter delay only lets the next
    /// instruction issue sooner; the same accumulator comes back 32 IMMAs later and the fragments
    /// wait on their scoreboard. UNVERIFIED: that IMMA needs nothing more; the CPU check is the test.
    pub imma_delay: u8,
    /// Copies spread (T5 fix 7, the master's loads among the math, maxas's idea): the next tile's
    /// 6 LDGSTS go one after each 5th IMMA of the first k step, LDGDEPBAR after them.
    pub spread: bool,
    /// LDSM prefetch (T5 fix 8): the second k step's LDSMs go to the second register set in the
    /// middle of the first k step's IMMAs (after the 16th), on scoreboard 3.
    pub prefetch: bool,
    /// L2 policies (T5 fix 9, the master's knobs 16384 and 4096): A evict_last 0.75 (UR4/UR5),
    /// Bt evict_normal (UR6/UR7), on every LDGSTS (sm80async::ldgsts_128_policy).
    pub l2: bool,
    /// The barrier in the middle of the tile (T5 fix 10, the master's barrier at step bk - 2):
    /// copies go 2 tiles ahead (not stages - 1); after a tile's first k step, DEPBAR.LE 1 and
    /// BAR.SYNC make the next tile ready, so no barrier stands at a tile's start. Needs 4 stages.
    pub midbar: bool,
    /// The loop's place in its 128-byte lines (T5 fix 11, the master's knob 41943040): NOPs before
    /// the loop so its first instruction is the (pad - 1)th of a line (pad 1 .. 8; 0 = as it falls).
    pub pad: u32,
    /// Light stores (T5 fix 12): the 128 stores at delay 2 without a NOP before each; one NOP
    /// before the first. VO's NOP rule came from a store right after the MOV of its data (fact b in
    /// sm70sched); here the data was written by IMMAs long before. The CPU check is the test.
    pub light_stores: bool,
    /// Cross-tile prefetch (T5 fix 13): with midbar the next tile is ready after the mid barrier,
    /// so its first k step's LDSMs go into set 0 in the middle of this tile's second k step's
    /// IMMAs (after the 16th). The first tile's come right after the prologue's barrier. The last
    /// tile's prefetch reads stale shared memory that is never used. Needs midbar and prefetch.
    pub xprefetch: bool,
    /// IMMA order (T5 fix 15): column-major over the 4 x 8 tiles (the same B fragment for 4 IMMAs
    /// in a row) instead of row-major (the same A for 8).
    pub jmajor: bool,
    /// Copies spread every `spread_every` IMMAs (T5 fix 17; 0 = 5).
    pub spread_every: u32,
    /// Where the second k step's LDSMs go among the first k step's IMMAs (T5 fix 18; 0 = after the 16th).
    pub pre_at: u32,
    /// Serpentine raster (T5 fix 19, the master's knob 2097152): odd groups of gr block rows walk
    /// the block columns backwards, so a group starts where the last one ended.
    pub serpentine: bool,
    /// IMMA operand reuse (T6 fix 9): the A fragment marked .reuse when the next IMMA reads the
    /// same A (row-major order: 7 of every 8). ptxas 12.4 writes it so (docs/ref/prmt_reuse_probe.sass:
    /// `IMMA ... R12.reuse.ROW` = scheduling word bit 26, the reuse mask's bit 0).
    pub reuse: bool,
    /// One launch for several products (T6 fix 6): planes (count, A stride, Bt stride, C stride in
    /// bytes); blockIdx.y picks the plane (S2R SR_CTAID.Y = 0x26: UNVERIFIED, from NAK's numbering
    /// next to CTAID.X 0x25; the CPU check of every plane is the test). (0, ..) = one product.
    pub planes: (u32, u64, u64, u64),
    /// Reduced 16-bit output (T6 fix 5): (16-bit plane base, its stride, the constants table).
    /// The epilogue makes every int32 sum c into r' = c + p - RN(c / p) p in [p/2 - 1, 3p/2 + 1]
    /// (exact6's arithmetic: c + p 2^20, the shift by 14, I2FP, FFMA with 1.5 2^23) and packs the
    /// two columns 2t, 2t+1 into one word by PRMT 0x5410. The table holds, for plane y at
    /// table + 32 y: 1/p, -p, p (f32), p << 20, 16384 mod p. The epilogue is timed by sm70timed.
    /// (0, 0, 0) = int32 output.
    pub reduce16: (u64, u64, u64),
    /// Debug of reduce16: store the table words read, then exit.
    pub dbg16: bool,
    /// The reduced epilogue scheduled serially (VO's way) instead of by sm70timed.
    pub serial16: bool,
    /// Byte output (fix B1, on top of reduce16's table): with reduce16 set, store r = c - RN(c/p) p
    /// (|r| <= p/2 + 1: an int8 for p <= 253, and for 256 any byte is r mod 256) as one byte, the 4
    /// bytes of a word from 2 neighbouring 8-wide tiles: a row's 16-byte group at position
    /// n0 + 16 jp holds, at byte 4t + k, column n0 + 16 jp + 2t + (k & 1) + 8 (k >> 1).
    /// reduce16.0 is then the byte planes' base, reduce16.1 their stride.
    pub bytes: bool,
    /// Structural S1: the set-up (everything before the prologue's copies) timed by sm70timed
    /// instead of serial; a NOP waiting on all scoreboards after it either way.
    pub timed_setup: bool,
    /// INT4 (IMMA.16864.S4.S4): k counts bytes, two int4 a byte (low nibble first), so the
    /// product runs over 2 k int4 values.
    pub s4: bool,
    // The INT2/4 fixes (2026-12-01, the owner's 400 tera-ops goal). Each is one knob, tested alone.
    /// I1: the C stores as STG.E.64 (columns 2t and 2t + 1 of a row: the m16n8 accumulator's c0, c1
    /// and c2, c3, PTX ISA mma fragment layout), 64 stores a thread instead of 128; a row's 4
    /// threads write one whole 32-byte sector. Encoding: sm70::store_global_64 (ptxas probe).
    pub stg64: bool,
    /// I2: the C stores evict-first (STG.E.EF, ptxas `st.global.cs`; ccshape knob 8192's rule):
    /// C is written once. UNVERIFIED that it helps here.
    pub store_ef: bool,
    /// I3: NOPs before the epilogue (0 = 4, each delay 15 and waiting on every scoreboard). Fewer
    /// lets the stores start sooner. UNVERIFIED: the IMMAs' results must be in by the first store
    /// (IMMA has no scoreboard here); the CPU check is the test.
    pub epi_nops: u32,
    /// I4: serpentine IMMA order (odd rows of the 4 x 8 tiles walk j backwards, CUTLASS's warp-level
    /// mma order, BSD-3): a row change keeps the same B fragment. A reuse (Opt2::reuse) follows the rows.
    pub serp_imma: bool,
    /// I5: the mid barrier (midbar) after IMMA `midbar_at` of the first k step (1 .. 31; 0 = after
    /// the step, as before). If this tile's copies are not all asked by then, DEPBAR.LE 0 instead of
    /// 1 (cp.async.wait_group counts committed groups only, PTX ISA). UNVERIFIED on SASS's DEPBAR.
    pub midbar_at: u32,
    /// I6: where the spread copies go (needs spread): 0 among the first k step's IMMAs (as before),
    /// 1 among the second step's, 2 half in each. The mid barrier then waits with LE 0 (I5's rule).
    pub spread_where: u32,
    /// I7: early scoreboards: a k step's first A and B LDSMs (all that IMMAs 0 and 1 read) on their
    /// own scoreboard (sb + 2: 4 and 5, unused elsewhere), asked first; IMMA 0 waits on it and
    /// IMMA 2 on the rest, so the math starts before all 8 LDSMs are in. Not with jmajor or xprefetch.
    pub early_sb: bool,
}

impl Opt2 {
    pub fn shared_bytes(&self) -> u32 {
        self.stages.max(2) * SH_STAGE
    }
}

const SH_STAGE: u32 = 24576; // A 128 x 64 (8 KB) + Bt 256 x 64 (16 KB)
const SH_B: u32 = 8192;

/// gemm2 (T5 fix 1): block tile 128 x 256 (the master's), 8 warps (2 x 4), warp tile 64 x 64 =
/// 4 x 8 IMMA tiles, k tile 64 (2 IMMA k steps).
/// - Global to shared by LDGSTS (16 bytes each: A 2 a thread, Bt 4), 2 stages, the loop written
///   for 2 tiles a pass (constant stage offsets), the last pass's last copy left out.
/// - A tile t: DEPBAR.LE 0 (this thread's copies of t landed), BAR.SYNC (everyone's landed and
///   everyone is past tile t - 1), the copies of t + 1, LDGDEPBAR, then t's math.
/// - Shared to registers by LDSM.x4: A, one a 16 x 32 tile; Bt, one a pair of 8-wide tiles.
///   (The T3 layout is ldmatrix's: matrix q's row r is lane 8q + r's address.)
/// - Scoreboards: 0 the copy groups (LDGDEPBAR / DEPBAR), 1 the copies' register reads, 2 the
///   LDSMs. IMMAs: delay 15 (ptxas's); the first of a k step waits on 2.
pub fn gemm2(a: u64, bt: u64, c: u64, m: u32, n: u32, k: u32, o: Opt2) -> Result<Gemm1, String> {
    use crate::sm80async as asy;
    const BM2: u32 = 128;
    const BN2: u32 = 256;
    if m % BM2 != 0 || n % BN2 != 0 || k % 128 != 0 || !(n / BN2).is_power_of_two() || k < 256 {
        return Err(format!("m {m} a multiple of {BM2}, n {n} of {BN2} (a power of 2 of them), k {k} of 128 and >= 256"));
    }
    window("A", a, m as u64 * k as u64)?;
    window("Bt", bt, n as u64 * k as u64)?;
    window("C", c, 4 * m as u64 * n as u64)?;
    let fe = |e: &dyn core::fmt::Debug| format!("{e:?}");
    let mut l: Vec<Inst> = Vec::new();
    macro_rules! p {
        ($x:expr) => {
            l.push($x.map_err(|e| fe(&e))?)
        };
    }
    use sm70bits::Logic::{And, Xor};
    let lg = |x: u32| x.trailing_zeros() as u8;
    // Temporaries in the accumulator range (zeroed at the end of the set-up).
    let t = |i: u8| 150 + i;
    // R0 tid, R10 block, R3 lane, R2 warp, R6 wm, R7 wn, R8 bm, R9 bn.
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X));
    p!(sm70ops::s2r(10, sm70ops::SV_CTAID_X));
    p!(sm70bits::lop_imm(3, 0, 31, And));
    p!(sm70bits::shr_imm(2, 0, 5, false));
    p!(sm70bits::shr_imm(6, 2, 2, false));
    p!(sm70bits::lop_imm(7, 2, 3, And));
    let gr = o.raster.max(1);
    if !gr.is_power_of_two() || (m / BM2) % gr != 0 {
        return Err(format!("raster {gr}: a power of 2 dividing the {} block rows", m / BM2));
    }
    if gr == 1 {
        p!(sm70bits::shr_imm(8, 10, lg(n / BN2), false));
        p!(sm70bits::lop_imm(9, 10, n / BN2 - 1, And));
    } else {
        p!(sm70bits::shr_imm(8, 10, lg(gr) + lg(n / BN2), false));
        p!(sm70ops::shl_imm(8, 8, lg(gr)));
        p!(sm70bits::lop_imm(t(19), 10, gr - 1, And));
        p!(sm70ops::iadd3(8, 8, t(19)));
        p!(sm70bits::shr_imm(9, 10, lg(gr), false));
        p!(sm70bits::lop_imm(9, 9, n / BN2 - 1, And));
        if o.serpentine {
            // bn ^= (nb - 1) when the group number (b >> (lg gr + lg nb)) is odd.
            p!(sm70bits::shr_imm(t(19), 10, lg(gr) + lg(n / BN2), false));
            p!(sm70bits::lop_imm(t(19), t(19), 1, And));
            p!(sm70::mov_imm(t(20), 0));
            p!(sm70fp::imad_imm(t(19), t(19), n / BN2 - 1, t(20)));
            p!(sm70bits::lop(9, 9, t(19), Xor));
        }
    }
    let np = o.planes.0.max(1);
    if np > 1 {
        window("A planes", a, o.planes.1 * np as u64)?;
        window("Bt planes", bt, o.planes.2 * np as u64)?;
        window("C planes", c, o.planes.3 * np as u64)?;
        if o.planes.1 > u32::MAX as u64 || o.planes.2 > u32::MAX as u64 || o.planes.3 > u32::MAX as u64 {
            return Err("plane strides above 4 GB".into());
        }
        p!(sm70ops::s2r(t(21), 0x26)); // blockIdx.y
    }
    // Copies: row t(0) = tid >> 2, chunk t(1) = tid & 3, swizzled chunk t(3); R20 = shared address.
    p!(sm70bits::shr_imm(t(0), 0, 2, false));
    p!(sm70bits::lop_imm(t(1), 0, 3, And));
    if o.swizzle {
        p!(sm70bits::shr_imm(t(2), t(0), 1, false));
        p!(sm70bits::lop_imm(t(2), t(2), 3, And));
        p!(sm70bits::lop(t(3), t(1), t(2), Xor));
    } else {
        p!(sm70fp::mov(t(3), t(1)));
    }
    p!(sm70ops::shl_imm(t(4), t(3), 4));
    p!(sm70fp::imad_imm(20, t(0), 64, t(4)));
    // Global pointers: A rows bm 128 + row (+ 64), Bt rows bn 256 + row (+ 64 j), byte chunk 16.
    p!(sm70ops::shl_imm(t(5), t(1), 4));
    p!(sm70fp::imad_imm(t(6), 8, BM2, t(0)));
    p!(sm70::mov_imm(22, a as u32));
    p!(sm70fp::imad_imm(22, t(6), k, 22));
    p!(sm70ops::iadd3(22, 22, t(5)));
    p!(sm70::mov_imm(23, (a >> 32) as u32));
    p!(sm70ops::iadd3_imm(24, 22, 64 * k));
    p!(sm70::mov_imm(25, (a >> 32) as u32));
    p!(sm70fp::imad_imm(t(7), 9, BN2, t(0)));
    p!(sm70::mov_imm(26, bt as u32));
    p!(sm70fp::imad_imm(26, t(7), k, 26));
    p!(sm70ops::iadd3(26, 26, t(5)));
    p!(sm70::mov_imm(27, (bt >> 32) as u32));
    for j in 1..4u32 {
        p!(sm70ops::iadd3_imm((26 + 2 * j) as u8, 26, j * 64 * k));
        p!(sm70::mov_imm((27 + 2 * j) as u8, (bt >> 32) as u32));
    }
    let pa = |i: u32| (22 + 2 * i) as u8;
    let pb = |j: u32| (26 + 2 * j) as u8;
    // LDSM bases. A: row wm 64 + (L & 7) + 8 ((L >> 3) & 1), chunk (2s + (L >> 4)) ^ swz -> R34, R35.
    p!(sm70bits::lop_imm(t(8), 3, 7, And));
    p!(sm70bits::shr_imm(t(9), 3, 3, false));
    p!(sm70bits::lop_imm(t(9), t(9), 1, And));
    p!(sm70bits::shr_imm(t(10), 3, 4, false));
    p!(sm70fp::imad_imm(t(11), t(9), 8, t(8)));
    p!(sm70fp::imad_imm(t(11), 6, 64, t(11))); // A row
    p!(sm70fp::imad_imm(t(12), t(10), 8, t(8)));
    p!(sm70fp::imad_imm(t(12), 7, 64, t(12))); // Bt row: wn 64 + (L & 7) + 8 (L >> 4)
    for (row, half, s, dst, base) in [(t(11), t(10), 0u32, 34u8, 0u32), (t(11), t(10), 1, 35, 0), (t(12), t(9), 0, 36, SH_B), (t(12), t(9), 1, 37, SH_B)] {
        // chunk = (2 s + half) ^ swz(row)
        p!(sm70ops::iadd3_imm(t(13), half, 2 * s));
        if o.swizzle {
            p!(sm70bits::shr_imm(t(14), row, 1, false));
            p!(sm70bits::lop_imm(t(14), t(14), 3, And));
            p!(sm70bits::lop(t(13), t(13), t(14), Xor));
        }
        p!(sm70ops::shl_imm(t(13), t(13), 4));
        p!(sm70fp::imad_imm(dst, row, 64, t(13)));
        if base != 0 {
            p!(sm70ops::iadd3_imm(dst, dst, base));
        }
    }
    // C pointer R40: row bm 128 + wm 64 + g, column bn 256 + wn 64 + 2t.
    p!(sm70bits::shr_imm(t(15), 3, 2, false));
    p!(sm70bits::lop_imm(t(16), 3, 3, And));
    p!(sm70fp::imad_imm(t(17), 8, BM2, t(15)));
    p!(sm70fp::imad_imm(t(17), 6, 64, t(17)));
    p!(sm70ops::shl_imm(t(18), t(16), 1));
    p!(sm70fp::imad_imm(t(18), 9, BN2, t(18)));
    p!(sm70fp::imad_imm(t(18), 7, 64, t(18)));
    p!(sm70::mov_imm(40, c as u32));
    p!(sm70fp::imad_imm(40, t(17), 4 * n, 40));
    p!(sm70fp::imad_imm(40, t(18), 4, 40));
    p!(sm70::mov_imm(41, (c >> 32) as u32));
    let r16 = o.reduce16.0 != 0;
    if r16 {
        let (c16, s16, tbl) = o.reduce16;
        window("16-bit planes", c16, 2 * m as u64 * n as u64 + s16 * (np as u64 - 1))?;
        p!(sm70::mov_imm(42, c16 as u32));
        if o.bytes {
            // c8 + row n + (the warp's column base + 2t) + 2t = c8 + row n + n0 + 4t
            p!(sm70fp::imad_imm(42, t(17), n, 42));
            p!(sm70ops::iadd3(42, 42, t(18)));
            p!(sm70fp::imad_imm(42, t(16), 2, 42));
        } else {
            p!(sm70fp::imad_imm(42, t(17), 2 * n, 42));
            p!(sm70fp::imad_imm(42, t(18), 2, 42));
        }
        p!(sm70::mov_imm(43, (c16 >> 32) as u32));
        p!(sm70::mov_imm(16, tbl as u32));
        p!(sm70::mov_imm(17, (tbl >> 32) as u32));
        if np > 1 {
            p!(sm70fp::imad_imm(42, t(21), s16 as u32, 42));
            p!(sm70fp::imad_imm(16, t(21), 32, 16));
        }
    }
    if np > 1 {
        for pr in [22u8, 24] {
            p!(sm70fp::imad_imm(pr, t(21), o.planes.1 as u32, pr));
        }
        for j in 0..4u8 {
            p!(sm70fp::imad_imm(26 + 2 * j, t(21), o.planes.2 as u32, 26 + 2 * j));
        }
        p!(sm70fp::imad_imm(40, t(21), o.planes.3 as u32, 40));
    }
    p!(sm70::mov_imm(38, 0));
    if o.l2 {
        p!(asy::umov_imm(4, 0));
        p!(asy::umov_imm(5, asy::POLICY_EVICT_LAST_075));
        p!(asy::umov_imm(6, 0));
        p!(asy::umov_imm(7, asy::POLICY_EVICT_NORMAL));
    }
    // The LDSM bases of stages 2 and 3 (LDSM's offset field is taken as 16 bits here).
    for (hi, lo) in [(12u8, 34u8), (13, 35), (14, 36), (15, 37)] {
        p!(sm70ops::iadd3_imm(hi, lo, 2 * SH_STAGE));
    }
    let acc = |i: u32, j: u32| (76 + 4 * (8 * i + j)) as u8;
    let fa = |i: u32| (44 + 4 * i) as u8;
    let fb = |j: u32| (60 + 2 * j) as u8;
    for r in 76..204u32 {
        p!(sm70::mov_imm(r as u8, 0));
    }
    let setup = l.len();
    if o.timed_setup {
        crate::sm70timed::apply(&mut l[..setup]).map_err(|e| format!("timing the set-up: {e}"))?;
    } else {
        let kinds: Vec<sm70sched::Kind> = (0..setup).map(|_| sm70sched::Kind::Fixed).collect();
        for (inst, d) in l.iter_mut().zip(sm70sched::serial(&kinds)) {
            deps(inst, d);
        }
    }
    let mut x = sm70::nop();
    deps(&mut x, dd(15, None, None, 0x3F));
    l.push(x);

    // The copies of one tile into `stage` with global offset `goff` (bytes along k).
    let copies = |l: &mut Vec<Inst>, stage: u32, goff: u32| -> Result<(), String> {
        for i in 0..2u32 {
            let mut x = if o.l2 { asy::ldgsts_128_policy(20, (stage * SH_STAGE + 4096 * i) as i32, pa(i), goff as i32, 4) } else { asy::ldgsts_128(20, (stage * SH_STAGE + 4096 * i) as i32, pa(i), goff as i32) }.map_err(|e| fe(&e))?;
            deps(&mut x, dd(1, None, Some(1), 0));
            l.push(x);
        }
        for j in 0..4u32 {
            let mut x = if o.l2 { asy::ldgsts_128_policy(20, (stage * SH_STAGE + SH_B + 4096 * j) as i32, pb(j), goff as i32, 6) } else { asy::ldgsts_128(20, (stage * SH_STAGE + SH_B + 4096 * j) as i32, pb(j), goff as i32) }.map_err(|e| fe(&e))?;
            deps(&mut x, dd(1, None, Some(1), 0));
            l.push(x);
        }
        l.push(asy::ldgdepbar());
        Ok(())
    };
    // One tile's math on `stage`: 2 k steps of 8 LDSM.x4 and 32 IMMAs.
    let math = |l: &mut Vec<Inst>, stage: u32, cps: Vec<Inst>, next: u32| -> Result<(), String> {
        // Set 0 (R44 ..) for k step 0, set 1 (R204 ..) for k step 1 when fragbuf.
        let two = o.fragbuf || o.prefetch;
        let fa_s = |s: u32, i: u32| if two && s == 1 { (204 + 4 * i) as u8 } else { fa(i) };
        let fb_s = |s: u32, j: u32| if two && s == 1 { (220 + 2 * j) as u8 } else { fb(j) };
        let lds_at = |l: &mut Vec<Inst>, stage: u32, s: u32, sb: u8| -> Result<(), String> {
            let (abase, bbase) = if stage < 2 { (34u8, 36u8) } else { (12u8, 14u8) };
            let soff = (stage % 2) * SH_STAGE;
            // (A or B, index): I7 asks A0 and B0 first, on scoreboard sb + 2.
            let order: Vec<(bool, u32)> = if o.early_sb {
                [(true, 0), (false, 0), (true, 1), (true, 2), (true, 3), (false, 1), (false, 2), (false, 3)].to_vec()
            } else {
                (0..4).map(|i| (true, i)).chain((0..4).map(|jp| (false, jp))).collect()
            };
            for (is_a, i) in order {
                let mut x = if is_a {
                    ldsm_m88(4, fa_s(s, i), abase + s as u8, (soff + 1024 * i) as i32, 0)
                } else {
                    ldsm_m88(4, fb_s(s, 2 * i), bbase + s as u8, (soff + 1024 * i) as i32, 0)
                }
                .map_err(|e| format!("{e}"))?;
                let board = if o.early_sb && i == 0 { sb + 2 } else { sb };
                deps(&mut x, dd(1, Some(board), None, 0));
                l.push(x);
            }
            Ok(())
        };
        let lds = |l: &mut Vec<Inst>, s: u32, sb: u8| lds_at(l, stage, s, sb);
        let mmas = |l: &mut Vec<Inst>, s: u32, wait: u8| -> Result<(), String> {
            let mut first = true;
            for q in 0..32u32 {
                let (i, j) = if o.jmajor {
                    (q % 4, q / 4)
                } else if o.serp_imma && (q / 8) % 2 == 1 {
                    (q / 8, 7 - q % 8)
                } else {
                    (q / 8, q % 8)
                };
                {
                    let mut x = (if o.s4 { imma_16864_s4 } else { imma_16832_s8 })(acc(i, j), fa_s(s, i), fb_s(s, j), acc(i, j), false, 0).map_err(|e| format!("{e}"))?;
                    // I7: IMMA 0 waits on the early scoreboard (mask << 2), IMMA 2 on the rest.
                    let w = if o.early_sb { if first { wait << 2 } else if q == 2 { wait } else { 0 } } else if first { wait } else { 0 };
                    let mut d = dd(if o.imma_delay == 0 { 15 } else { o.imma_delay }, None, None, w);
                    if o.reuse && !o.jmajor && q % 8 < 7 {
                        d.reuse_mask = 1;
                    }
                    deps(&mut x, d);
                    first = false;
                    l.push(x);
                }
            }
            Ok(())
        };
        if !o.spread {
            l.extend_from_slice(&cps);
        }
        // Step 0's IMMAs in their own list, so copies and LDSMs can go between them.
        let mut m0: Vec<Inst> = Vec::new();
        if o.fragbuf {
            lds(l, 0, 2)?;
            lds(l, 1, 3)?;
            mmas(&mut m0, 0, 4)?;
        } else {
            if !o.xprefetch {
                lds(l, 0, 2)?;
            }
            mmas(&mut m0, 0, 4)?;
        }
        let mut pre: Vec<Inst> = Vec::new();
        if o.prefetch && !o.fragbuf {
            lds(&mut pre, 1, 3)?;
        }
        // The copies (cps: LDGSTSs, then LDGDEPBAR): `emit` asks the next one (LDGDEPBAR right after
        // the last copy). I6: how many go among step 0's IMMAs.
        let every = if o.spread_every == 0 { 5 } else { o.spread_every } as usize;
        let limit0 = match o.spread_where {
            1 => 0,
            2 => cps.len().saturating_sub(1) / 2,
            _ => cps.len(),
        };
        let emit = |l: &mut Vec<Inst>, ci: &mut usize| {
            l.push(cps[*ci]);
            *ci += 1;
            if *ci == cps.len() - 1 {
                l.push(cps[*ci]);
                *ci += 1;
            }
        };
        let midbar_now = |l: &mut Vec<Inst>, all_out: bool| -> Result<(), String> {
            l.push(asy::depbar_le(if all_out { 1 } else { 0 }).map_err(|e| fe(&e))?);
            l.push(asy::bar_sync(0, 0).map_err(|e| fe(&e))?);
            Ok(())
        };
        let (mut ci, mut pi, mut mb) = (0usize, false, false);
        for (n, x) in m0.into_iter().enumerate() {
            l.push(x);
            if o.spread && n % every == 1 && ci < limit0 {
                emit(l, &mut ci);
            }
            if n == (if o.pre_at == 0 { 15 } else { o.pre_at as usize - 1 }) && !pi {
                l.extend_from_slice(&pre);
                pi = true;
            }
            if o.midbar && o.midbar_at > 0 && n + 1 == o.midbar_at as usize && !mb {
                midbar_now(l, !o.spread || ci == cps.len())?;
                mb = true;
            }
        }
        while o.spread && ci < limit0 {
            emit(l, &mut ci);
        }
        if o.midbar && !mb {
            midbar_now(l, !o.spread || ci == cps.len())?;
        }
        let mut m1: Vec<Inst> = Vec::new();
        if two {
            if !o.fragbuf && !o.prefetch {
                lds(l, 1, 3)?;
            }
            mmas(&mut m1, 1, 8)?;
        } else {
            lds(l, 1, 2)?;
            mmas(&mut m1, 1, 4)?;
        }
        for (n, x) in m1.into_iter().enumerate() {
            l.push(x);
            if two && o.xprefetch && n == 15 {
                lds_at(l, next, 0, 2)?;
            }
            if o.spread && n % every == 1 && ci < cps.len() {
                emit(l, &mut ci);
            }
        }
        while o.spread && ci < cps.len() {
            emit(l, &mut ci);
        }
        Ok(())
    };
    if o.early_sb && (o.jmajor || o.xprefetch) {
        return Err("early_sb: not with jmajor or xprefetch".into());
    }
    if o.spread_where > 2 || (o.spread_where > 0 && !o.spread) {
        return Err("spread_where: 0, 1 or 2, and needs spread".into());
    }
    if o.midbar_at > 31 {
        return Err("midbar_at: 1 .. 31 (0 = after the first k step)".into());
    }
    let st = o.stages.max(2);
    if st != 2 && st != 4 {
        return Err(format!("stages {st}: 2 or 4"));
    }
    let sync = |l: &mut Vec<Inst>| -> Result<(), String> {
        l.push(asy::depbar_le((st - 2) as u8).map_err(|e| fe(&e))?);
        l.push(asy::bar_sync(0, 0).map_err(|e| fe(&e))?);
        Ok(())
    };
    if o.midbar && st != 4 {
        return Err("midbar needs 4 stages".into());
    }
    let look = if o.midbar { 2 } else { st - 1 };
    // Prologue: tiles 0 .. look - 1 into stages 0 .. look - 1 (with midbar, then tile 0's sync).
    for q in 0..look {
        copies(&mut l, q, 64 * q)?;
    }
    if o.midbar {
        l.push(asy::depbar_le(1).map_err(|e| fe(&e))?);
        l.push(asy::bar_sync(0, 0).map_err(|e| fe(&e))?);
    }
    if o.xprefetch {
        if !(o.midbar && o.prefetch) {
            return Err("xprefetch needs midbar and prefetch".into());
        }
        // Tile 0's first k step into set 0 (stage 0, A at R34, Bt at R36).
        for i in 0..4u32 {
            let mut x = ldsm_m88(4, fa(i), 34, (1024 * i) as i32, 0).map_err(|e| format!("{e}"))?;
            deps(&mut x, dd(1, Some(2), None, 0));
            l.push(x);
        }
        for jp in 0..4u32 {
            let mut x = ldsm_m88(4, fb(2 * jp), 36, (1024 * jp) as i32, 0).map_err(|e| format!("{e}"))?;
            deps(&mut x, dd(1, Some(2), None, 0));
            l.push(x);
        }
    }
    let tiles = k / 64;
    let passes = tiles / st;
    // The loop: st tiles a pass (constant stage offsets); passes 0 .. passes - 2, then the last
    // pass, whose copies past the last tile are empty groups.
    if o.pad > 0 {
        while l.len() % 8 != (o.pad - 1) as usize % 8 {
            let mut x = sm70::nop();
            deps(&mut x, dd(1, None, None, 0));
            l.push(x);
        }
    }
    let top = l.len();
    for last in [false, true] {
        for q in 0..st {
            if !o.midbar {
                sync(&mut l)?;
            }
            let ahead = q + look; // the tile asked now, counted from the pass's first tile
            let mut cps: Vec<Inst> = Vec::new();
            if last && (passes - 1) * st + ahead >= tiles {
                cps.push(asy::ldgdepbar());
            } else {
                copies(&mut cps, ahead % st, 64 * ahead)?;
            }
            math(&mut l, q, cps, (q + 1) % st)?;
        }
        if !last {
            for p in [pa(0), pa(1), pb(0), pb(1), pb(2), pb(3)] {
                let mut x = sm70ops::iadd3_imm(p, p, 64 * st).map_err(|e| fe(&e))?;
                deps(&mut x, dd(6, None, None, 2));
                l.push(x);
            }
            let mut x = sm70ops::iadd3_imm(38, 38, 1).map_err(|e| fe(&e))?;
            deps(&mut x, dd(6, None, None, 0));
            l.push(x);
            let mut x = sm70ops::isetp_imm(0, sm70ops::Cmp::Lt, false, 38, passes - 1).map_err(|e| fe(&e))?;
            deps(&mut x, dd(13, None, None, 0));
            l.push(x);
            let here = (l.len() as i32 + 1) * 16;
            let mut x = sm70ops::bra(top as i32 * 16 - here, Some((0, false))).map_err(|e| fe(&e))?;
            deps(&mut x, dd(15, None, None, 0));
            l.push(x);
        }
    }
    // Epilogue: NOPs (I3: epi_nops, 0 = 4), then the 128 stores (a NOP before each, VO's rule).
    for _ in 0..(if o.epi_nops == 0 { 4 } else { o.epi_nops }) {
        let mut x = sm70::nop();
        deps(&mut x, dd(15, None, None, 0x3F));
        l.push(x);
    }
    if r16 {
        // The reduced epilogue, timed by sm70timed as one piece (after the NOPs nothing is in flight).
        let e0 = l.len();
        let pe = |r: Result<Inst, Error>| r.map_err(|e| format!("{e}"));
        l.push(sm70bits::load_global(44, 16, 0, 4).map_err(|e| fe(&e))?); // 1/p, -p, p, p << 20
        l.push(sm70bits::load_global(48, 16, 16, 4).map_err(|e| fe(&e))?); // 16384 mod p
        l.push(sm70::mov_imm(64, 0x4B40_0000).map_err(|e| fe(&e))?);
        l.push(sm70::mov_imm(65, 0xCB40_0000).map_err(|e| fe(&e))?);
        if o.dbg16 {
            // Debug: the table words as this thread read them, at the plane's start (every thread
            // writes the same words of its plane), then exit.
            l.push(sm70::mov_imm(68, (o.reduce16.0) as u32).map_err(|e| fe(&e))?);
            l.push(sm70::mov_imm(69, (o.reduce16.0 >> 32) as u32).map_err(|e| fe(&e))?);
            if np > 1 {
                l.push(sm70ops::s2r(70, 0x26).map_err(|e| fe(&e))?);
                l.push(sm70fp::imad_imm(68, 70, o.reduce16.1 as u32, 68).map_err(|e| fe(&e))?);
            }
            for (k, r) in [44u8, 45, 46, 47, 48, 16, 17].iter().enumerate() {
                l.push(sm70::nop());
                l.push(sm70::store_global_32(68, *r, 4 * k as i32).map_err(|e| fe(&e))?);
            }
            l.push(sm70::exit());
            crate::sm70timed::apply(&mut l[e0..]).map_err(|e| format!("timing the epilogue: {e}"))?;
            return Ok(Gemm1 { words: l.iter().flat_map(|i| i.iter().copied()).collect(), registers: if o.fragbuf || o.prefetch { 236 } else { 204 } + sm70::RESERVED_GPRS, grid: [(m / BM2) * (n / BN2), o.planes.0.max(1), 1], block: [256, 1, 1] });
        }
        let jmax: u32 = 8;
        for i in 0..4u32 {
            for j in 0..jmax {
                for w in 0..4u32 {
                    let cr = acc(i, j) + w as u8;
                    let (ta, tb, tc) = (52 + 3 * w as u8, 53 + 3 * w as u8, 54 + 3 * w as u8);
                    l.push(sm70ops::iadd3(cr, cr, 47).map_err(|e| fe(&e))?);
                    l.push(sm70bits::shr_imm(ta, cr, 14, false).map_err(|e| fe(&e))?);
                    l.push(sm70bits::lop_imm(tb, cr, 0x3FFF, sm70bits::Logic::And).map_err(|e| fe(&e))?);
                    l.push(sm70fp::imad(ta, ta, 48, tb).map_err(|e| fe(&e))?);
                    l.push(pe(i2fp_f32_s32(tb, ta, 0))?);
                    l.push(sm70fp::ffma(ta, tb, 44, 64).map_err(|e| fe(&e))?);
                    l.push(sm70fp::fadd(ta, ta, 65).map_err(|e| fe(&e))?);
                    if o.bytes {
                        l.push(sm70fp::ffma(tc, ta, 45, tb).map_err(|e| fe(&e))?); // r = vf - q p
                        l.push(sm70fp::fadd(cr, tc, 64).map_err(|e| fe(&e))?); // its low byte
                        continue;
                    }
                    l.push(sm70fp::fadd(tc, tb, 46).map_err(|e| fe(&e))?);
                    l.push(sm70fp::ffma(tb, ta, 45, tc).map_err(|e| fe(&e))?);
                    l.push(sm70fp::fadd(cr, tb, 64).map_err(|e| fe(&e))?); // the bits' low 16 = r'
                }
                if o.bytes {
                    if j % 2 == 1 {
                        // tiles j - 1 and j: row g's word [w0, w1 of j-1, w0, w1 of j], row g + 8's of w2, w3.
                        let (a0, a1) = (acc(i, j - 1), acc(i, j));
                        l.push(pe(prmt_imm(66, a0, 0x40, a0 + 1, 0))?);
                        l.push(pe(prmt_imm(67, a1, 0x40, a1 + 1, 0))?);
                        l.push(pe(prmt_imm(66, 66, 0x5410, 67, 0))?);
                        l.push(pe(prmt_imm(67, a0 + 2, 0x40, a0 + 3, 0))?);
                        l.push(pe(prmt_imm(68, a1 + 2, 0x40, a1 + 3, 0))?);
                        l.push(pe(prmt_imm(67, 67, 0x5410, 68, 0))?);
                        let off = i * 16 * n + (j / 2) * 16;
                        l.push(sm70::nop());
                        l.push(sm70::store_global_32(42, 66, off as i32).map_err(|e| fe(&e))?);
                        l.push(sm70::nop());
                        l.push(sm70::store_global_32(42, 67, (off + 8 * n) as i32).map_err(|e| fe(&e))?);
                    }
                    continue;
                }
                l.push(pe(prmt_imm(66, acc(i, j), 0x5410, acc(i, j) + 1, 0))?);
                l.push(pe(prmt_imm(67, acc(i, j) + 2, 0x5410, acc(i, j) + 3, 0))?);
                let off = i * 16 * 2 * n + j * 16;
                l.push(sm70::nop());
                l.push(sm70::store_global_32(42, 66, off as i32).map_err(|e| fe(&e))?);
                l.push(sm70::nop());
                l.push(sm70::store_global_32(42, 67, (off + 8 * 2 * n) as i32).map_err(|e| fe(&e))?);
            }
        }
        l.push(sm70::exit());
        if o.serial16 {
            let kinds: Vec<sm70sched::Kind> = l[e0..].iter().map(|i| crate::sm70timed::uses(i).map(|u| u.kind).unwrap_or(sm70sched::Kind::Fixed)).collect();
            for (inst, d) in l[e0..].iter_mut().zip(sm70sched::serial(&kinds)) {
                deps(inst, d);
            }
        } else {
            crate::sm70timed::apply(&mut l[e0..]).map_err(|e| format!("timing the epilogue: {e}"))?;
        }
        return Ok(Gemm1 {
            words: l.iter().flat_map(|i| i.iter().copied()).collect(),
            registers: if o.fragbuf || o.prefetch { 236 } else { 204 } + sm70::RESERVED_GPRS,
            grid: [(m / BM2) * (n / BN2), o.planes.0.max(1), 1],
            block: [256, 1, 1],
        });
    }
    for i in 0..4u32 {
        for j in 0..8u32 {
            for w in 0..4u32 {
                // I1: one STG.E.64 for w = 0, 1 (and for 2, 3).
                if o.stg64 && w % 2 == 1 {
                    continue;
                }
                let off = i * 16 * 4 * n + (w >> 1) * 8 * 4 * n + j * 8 * 4 + (w & 1) * 4;
                if !o.light_stores {
                    let mut x = sm70::nop();
                    deps(&mut x, dd(15, None, None, 0x3F));
                    l.push(x);
                }
                let mut x = if o.stg64 { sm70::store_global_64(40, acc(i, j) + w as u8, off as i32) } else { sm70::store_global_32(40, acc(i, j) + w as u8, off as i32) }.map_err(|e| fe(&e))?;
                if o.store_ef {
                    x[2] &= !(0xF << 20); // I2: eviction 84..87 = 0 (EF)
                }
                if o.light_stores {
                    deps(&mut x, dd(2, None, Some(1), 0));
                } else {
                    deps(&mut x, dd(15, None, Some(1), 0x3F));
                }
                l.push(x);
            }
        }
    }
    let mut x = sm70::exit();
    deps(&mut x, dd(15, None, None, 0x3F));
    l.push(x);
    Ok(Gemm1 {
        words: l.iter().flat_map(|i| i.iter().copied()).collect(),
        registers: if o.fragbuf || o.prefetch { 236 } else { 204 } + sm70::RESERVED_GPRS,
        grid: [(m / BM2) * (n / BN2), o.planes.0.max(1), 1],
        block: [256, 1, 1],
    })
}

// ───────────── T6: the rebuild's 64-bit and conversion instructions ─────────────
//
// From ptxas 12.4 (sm_89) on our probes docs/ref/rebuild_probe.ptx and rebuild_probe2.ptx
// (read back with nvdisasm -hex; tests/exacttc.rs writes these words back bit for bit):
// - `IMAD.WIDE.U32 R6, R6, -0x6543210f, RZ` = 0x9abcdef106067825 / 0x004fca00078e00ff:
//   opcode 0x825 (form 4, immediate), D pair 16..24, A 24..32, immediate 32..64, C = RZ at 64..72,
//   word 2 above C = 0x078e00 (copied as one value). Only C = RZ is offered: ptxas never wrote a
//   64-bit C in the probes, so a nonzero C pair is not known.
// - `IADD3 R4, P0, R4, R6, RZ` = 0x0000000604047210 / 0x008fe40007f1e0ff: opcode 0x210, D 16..24,
//   A 24..32, B 32..40, C = RZ at 64..72, word 2 above C = 0x07f1e0: the carry out to P0.
// - `IMAD.X R5, R5, 0x1, R7, P0` = 0x0000000105057824 / 0x000fe200000e0607: opcode 0x824, D, A,
//   immediate 1, C at 64..72, word 2 above C = 0x000e06: the carry in from P0.
// - `I2F.S64 R9, R4` = 0x0000000400097312 / 0x000e240000301400: opcode 0x312, D 16..24, the
//   source pair 32..40, word 2 = 0x00301400 (int64 to f32, round to nearest even: cvt.rn.f32.s64).
// - `I2FP.F32.S32 R9, R0` = 0x0000000000097245 / 0x000fc60000201400: opcode 0x245, D, source
//   32..40, word 2 = 0x00201400 (cvt.rn.f32.s32).

fn reg1(field: &'static str, r: u8) -> Result<u32, Error> {
    if r == 255 { Err(Error::Register { field, reg: r }) } else { Ok(r as u32) }
}

/// IMAD.WIDE.U32 d:d+1 = a * imm (u32 x u32 -> u64), plus RZ.
pub fn imad_wide_u32_imm(d: u8, a: u8, imm: u32, sched: u32) -> Result<Inst, Error> {
    let d = group("D pair", d, 2)?;
    let a = reg1("A", a)?;
    Ok([0x825 | 7 << 12 | d << 16 | a << 24, imm, 0x078e_00ff, sched])
}

/// IADD3 d, P0, a, b, RZ: d = a + b, the carry out in P0.
pub fn iadd3_carry(d: u8, a: u8, b: u8, sched: u32) -> Result<Inst, Error> {
    let (d, a, b) = (reg1("D", d)?, reg1("A", a)?, reg1("B", b)?);
    Ok([0x210 | 7 << 12 | d << 16 | a << 24, b, 0x07f1_e0ff, sched])
}

/// IMAD.X d, a, 0x1, c, P0: d = a + c + the carry in P0.
pub fn imad_x_carry(d: u8, a: u8, c: u8, sched: u32) -> Result<Inst, Error> {
    let (d, a, c) = (reg1("D", d)?, reg1("A", a)?, reg1("C", c)?);
    Ok([0x824 | 7 << 12 | d << 16 | a << 24, 1, 0x000e_0600 | c, sched])
}

/// I2F.S64 d, s:s+1: the signed 64-bit integer in the pair s, rounded to the nearest f32 (even).
pub fn i2f_s64(d: u8, s: u8, sched: u32) -> Result<Inst, Error> {
    let d = reg1("D", d)?;
    let s = group("source pair", s, 2)?;
    Ok([0x312 | 7 << 12 | d << 16, s, 0x0030_1400, sched])
}

/// I2FP.F32.S32 d, s: the signed 32-bit integer s to f32 (round to nearest even).
pub fn i2fp_f32_s32(d: u8, s: u8, sched: u32) -> Result<Inst, Error> {
    let (d, s) = (reg1("D", d)?, reg1("source", s)?);
    Ok([0x245 | 7 << 12 | d << 16, s, 0x0020_1400, sched])
}

/// What T6's new instructions read and write, for `sm70timed` (T6 fix 1). The carry forms are
/// told apart from VO's IADD3 / IMAD by their whole word 2 (VO's IADD3 has 0x07ffe0ff, its IMAD
/// immediate 0x000e00xx). Latency: IMAD.WIDE.U32 is FMA-class (sm70timed's cat: ptxas put its
/// dependent IADD3 5 cycles after it, docs/ref/rebuild_probe2.sass); I2F.S64 has a scoreboard in
/// ptxas's word (Load kind); I2FP has none (Fixed, latency 5 as ptxas times it).
pub fn uses(inst: &Inst) -> Option<crate::sm70timed::Uses> {
    use crate::sm70sched::Kind;
    let op = inst[0] & 0xFFF;
    let d = (inst[0] >> 16 & 0xFF) as u8;
    let a = (inst[0] >> 24 & 0xFF) as u8;
    let b = (inst[1] & 0xFF) as u8;
    let c = (inst[2] & 0xFF) as u8;
    let u = |kind, reads: alloc::vec::Vec<u8>, writes: alloc::vec::Vec<u8>, pr: alloc::vec::Vec<u8>, pw: alloc::vec::Vec<u8>| {
        Some(crate::sm70timed::Uses { kind, reads: reads.into_iter().filter(|&x| x != 255).collect(), writes, pred_reads: pr, pred_writes: pw })
    };
    match op {
        0x825 if inst[2] == 0x078e_00ff => u(Kind::Fixed, alloc::vec![a], alloc::vec![d, d + 1], alloc::vec![], alloc::vec![]),
        0x210 if inst[2] == 0x07f1_e0ff => u(Kind::Fixed, alloc::vec![a, b], alloc::vec![d], alloc::vec![], alloc::vec![0]),
        0x824 if inst[2] & 0xFFFF_FF00 == 0x000e_0600 => u(Kind::Fixed, alloc::vec![a, c], alloc::vec![d], alloc::vec![0], alloc::vec![]),
        0x312 if inst[2] == 0x0030_1400 => u(Kind::Load, alloc::vec![b, b + 1], alloc::vec![d], alloc::vec![], alloc::vec![]),
        // I2FP is fixed-latency: ptxas gives it no scoreboard and puts a dependent FFMA 5 cycles
        // after it (docs/ref/i2fp_latency_probe.sass); sm70timed's Alu row gives an FMA reader 5.
        // (Given a scoreboard as a Load, it raced: the reader waited on a scoreboard the card never
        // set, T6 fix 5, 2026-12-01.)
        0x245 if inst[2] == 0x0020_1400 => u(Kind::Fixed, alloc::vec![b], alloc::vec![d], alloc::vec![], alloc::vec![]),
        0x816 if inst[2] & 0xFFFF_FF00 == 0 => u(Kind::Fixed, alloc::vec![a, c], alloc::vec![d], alloc::vec![], alloc::vec![]),
        0x388 if inst[2] == 0x800 => u(Kind::Store, alloc::vec![a, b], alloc::vec![], alloc::vec![], alloc::vec![]),
        0x984 if inst[2] == 0x800 => u(Kind::Load, alloc::vec![a], alloc::vec![d], alloc::vec![], alloc::vec![]),
        _ => None,
    }
}

/// PRMT d, a, sel, c (immediate selector): d's byte i = the byte that nibble i of sel picks from
/// {a (0..3), c (4..7)} (PTX ISA prmt). ptxas 12.4, docs/ref/prmt_reuse_probe.sass:
/// `PRMT R8, R8, 0x40, R9` = 0x0000004008087816 / 0x004fe40000000009: opcode 0x816, D 16..24,
/// A 24..32, selector 32..64, C 64..72.
pub fn prmt_imm(d: u8, a: u8, sel: u32, c: u8, sched: u32) -> Result<Inst, Error> {
    let (d, a, c) = (reg1("D", d)?, reg1("A", a)?, reg1("C", c)?);
    Ok([0x816 | 7 << 12 | d << 16 | a << 24, sel, c, sched])
}

/// STS [a + off], v (32 bits), ptxas 12.4's plain register form (docs/ref/shared32_probe.sass:
/// `STS [R0+0x84], R7` = 0x0000840700007388 / 0x004fe80000000800): opcode 0x388, address 24..32,
/// value 32..40, offset 40..64, word 2 = 0x800 (B32). (sm70bits::store_shared_32 is NAK's
/// uniform-register form, 0x988; it has not run on the card.)
pub fn sts32(a: u8, v: u8, off: u32, sched: u32) -> Result<Inst, Error> {
    let (a, v) = (reg1("address", a)?, reg1("value", v)?);
    if off > 0xFF_FFFF {
        return Err(Error::Offset { offset: off as i32 });
    }
    Ok([0x388 | 7 << 12 | a << 24, v | off << 8, 0x800, sched])
}

/// LDS d, [a + off] (32 bits), ptxas's form (`LDS R9, [R0+0x104]` = 0x0001040000097984 /
/// 0x000e280000000800).
pub fn lds32(d: u8, a: u8, off: u32, sched: u32) -> Result<Inst, Error> {
    let (d, a) = (reg1("D", d)?, reg1("address", a)?);
    if off > 0xFF_FFFF {
        return Err(Error::Offset { offset: off as i32 });
    }
    Ok([0x984 | 7 << 12 | d << 16 | a << 24, off << 8, 0x800, sched])
}
