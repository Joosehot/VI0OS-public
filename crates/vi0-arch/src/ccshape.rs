//! THE TILE-SHAPE SWEEP (2026-11-29, the owner's plan): the CCommander's inner belt (`ccws`,
//! `--emr --belt --banks --l2`, the champion) with the block tile, the depth, the thread tile and
//! the warp's shape as parameters. Every fix of the champion is kept: no producer warp (every
//! thread copies its share of tile t + 2 with LDGSTS among its FFMAs, into 3 buffers, one
//! whole-block barrier a tile), shared loads one step ahead, pinned scoreboards, the swirl with
//! b's reuse and a's reuse, row ends against register bank conflicts, stay, blocks in groups of
//! rows, weak stores, and the L2 policies (A's copies evict_last, B's evict_first).
//!
//! Always 256 threads (8 warps an SM: every shape needs more than 128 registers, so one block an
//! SM). A thread's tile is `tm` x `tn`: rows wy * tm .. + tm, columns wx * 4 + h * 4 * TX + 0..4
//! (h < tn / 4), TX = bn / tn threads across. A warp is `wr` x `wc` threads (wr * wc = 32) of
//! the TY x TX grid, warps placed row by row.
//!
//! Shared memory, one buffer: A as [bm][RS] (RS = bk + 4, or bk with depth 32, to fit 3
//! buffers in 99 KB), then B as [bk][bn + 4]. A thread reads `g` steps of one row of A with one
//! load (g = 4: LDS.128; g = 2: LDS.64 when the registers do not allow 4).
//!
//! The order of each element's sum is k ascending, one FFMA a step, as the processor's
//! `fpmatmul::element`. With the champion's shape (128 x 128, depth 16, 8 x 8, warp 2 x 16) the
//! words are the champion's (a test checks it).

use alloc::{format, vec::Vec};
use crate::ccws::{Built, Error};
use crate::fpkernels::Matrices;
use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};
use crate::sm70sched;
use crate::sm80async as asy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub tm: u32,
    pub tn: u32,
    /// The warp: wr thread rows x wc thread columns.
    pub wr: u32,
    pub wc: u32,
    pub raster: u32,
    /// Experiments for the race (2026-11-29), 0 = none: 1 = B's loads before A's at a tile's
    /// start; 2 = a NOP waiting for the tile start's scoreboards before the first FFMA; 4 = a
    /// step's own loads after row 0 instead of after its first FFMA; 8 = no NOP (the champion's words).
    pub knob: u32,
}

impl Shape {
    pub const CHAMPION: Shape = Shape { bm: 128, bn: 128, bk: 16, tm: 8, tn: 8, wr: 2, wc: 16, raster: 8, knob: 0 };
    /// BANANADIAL (the owner's name, 2026-11-30): the best setting measured, 128x256x16, thread
    /// tile 8x16, warp 2x16, raster 8, knob 240 (16 A rows unpadded, 32 B rows unpadded, 64 shared
    /// loads among the FFMAs, 128 STG.E.128): 22.0476 teraflops (ncu, one launch, the card's own
    /// clock 2.36 GHz, 118.4 M cycles; docs/NSIGHT.md). `vi0os cubin ccommander --bananadial`.
    pub const BANANADIAL: Shape = Shape { bm: 128, bn: 256, bk: 16, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob: 240 };
    /// GOLDEN (the owner's name, 2026-11-30): the long-loop work merged in (cclong, Nuome's
    /// golden_ffma): the champion 41966064 + reuse over the shared loads (512) + four buffers
    /// (131072) + two tiles a pass over the four buffers (67108864) = knob 109206512. Measured
    /// (ncu, one launch, the card's own clock, docs/LONGLOOP.md section 12): bit-identical to the
    /// golden output, 22.690 TFLOPS at 2.31 GHz, 112.24 M cycles: THE CHAMPION from 2026-11-30
    /// (21.745 at 2.21 GHz in its first run, section 11).
    /// `vi0os cubin ccommander --golden`.
    pub const GOLDEN: Shape = Shape { bm: 128, bn: 256, bk: 16, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob: 109206512 };

    pub fn name(&self) -> alloc::string::String {
        format!("{}x{}x{} t{}x{} w{}x{}", self.bm, self.bn, self.bk, self.tm, self.tn, self.wr, self.wc)
    }
}

pub const THREADS: u32 = 256;
/// The most dynamic shared memory a block may have on sm_89 (99 KB).
pub const MAX_SHARED: u32 = 101_376;

fn e<E: core::fmt::Display>(x: E) -> Error {
    Error::Encode(format!("{x}"))
}

fn lg(v: u32) -> u8 {
    v.trailing_zeros() as u8
}

/// What a shape needs, or why it cannot be built.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub tx: u32,
    pub ty: u32,
    pub rs: u32,
    pub rb: u32,
    pub a_bytes: u32,
    pub stage: u32,
    pub g: u32,
    pub n_a: u32,
    pub n_b: u32,
    pub areg: u32,
    pub breg: u32,
    pub acc: u32,
    pub registers: u32,
    /// Where the copy pointer pairs live in the loop: R24 (the setup's place) or R12 (knob 2048).
    pub ptrs: u32,
    /// Shared buffers: 3, or 4 with knob 131072.
    pub stages: u32,
    /// Only the first half's copy pointers are kept (knob 2048 with more than 3 pairs).
    pub half_ptrs: bool,
}

/// Every knob bit the generator knows (2 is the race test's "NOP waiting", now always on).
/// (2026-11-30) An unknown bit is refused: a vi0os.exe built before a knob existed measured the
/// old kernel under the new knob's name without a word (logs/ncu/occ-20261130-162547 and
/// occ-20261130-163421); with this check such a binary stops instead.
pub const KNOWN_KNOBS: u32 = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 | 131072 | 262144 | 524288 | 1048576 | 2097152 | 4194304 | 8388608 | 16777216 | 33554432 | 67108864 | 134217728 | 268435456;

pub fn plan(s: &Shape) -> Result<Plan, Error> {
    let bad = |m: alloc::string::String| Err(Error::Shape(m));
    if s.knob & !KNOWN_KNOBS != 0 {
        return bad(format!("knob {}: bits {:#x} are not known to this build (a newer knob, an older binary?)", s.knob, s.knob & !KNOWN_KNOBS));
    }
    for (what, v) in [("bm", s.bm), ("bn", s.bn), ("bk", s.bk), ("tm", s.tm), ("tn", s.tn), ("wr", s.wr), ("wc", s.wc)] {
        if !v.is_power_of_two() {
            return bad(format!("{what} {v}: a power of 2"));
        }
    }
    if s.bm % s.tm != 0 || s.bn % s.tn != 0 || s.tn % 4 != 0 || s.bk % 4 != 0 {
        return bad(format!("{}: tiles must divide", s.name()));
    }
    let (ty, tx) = (s.bm / s.tm, s.bn / s.tn);
    if tx * ty != THREADS {
        return bad(format!("{}: {} threads, not 256 (8 warps)", s.name(), tx * ty));
    }
    if s.wr * s.wc != 32 || tx % s.wc != 0 || ty % s.wr != 0 {
        return bad(format!("{}: the warp {} x {} does not tile {} x {} threads", s.name(), s.wr, s.wc, ty, tx));
    }
    // KNOB 16 / 32, UNPADDED ROWS (2026-11-30): A's rows bk words apart (knob 16), B's bn (knob
    // 32). The champion's report (ncu source page, 128x256x8): A's LDGSTS 24 shared wavefronts and
    // 24 L2 sectors a warp instruction against an ideal 4 and 16, B's 10-11 and 24; in the
    // 128x128x32 report A's rows, unpadded there (rs = bk, to fit), gave 4.0 and 15.9 = the ideal,
    // and its reads of a no excess. So the padding, not the copy order, goes with the excess.
    // Reads stay conflict-free while a warp's quarter (LDS.128) or half (LDS.64) reads one row of
    // A (wc >= 8) and B's lanes read consecutive quads of one k row. Measured on the card
    // (2026-11-30, occ-20261130-151624, 128x256x8): knob 32 took B's copies to 4.0 wavefronts and
    // 16.0 sectors (the ideal); knob 16 took A's to 16.0 and 16.0 (wavefronts still 4x the
    // ideal). Both right, 0 differing words in 5 repeats; cycles 139.0 / 139.1 M against 139.4:
    // the excess was not what bound the time. UNVERIFIED: why a padded destination costs more.
    let rb = if s.knob & 32 != 0 { s.bn } else { s.bn + 4 };
    let stage_of = |rs: u32| 4 * s.bm * rs + 4 * s.bk * rb;
    // KNOB 131072, FOUR BUFFERS (2026-11-30, fix 1 of the third round): 4 shared buffers, so a
    // buffer's index rotates with IADD + AND 3 instead of IADD, ISETP, @P MOV (the champion 20976's
    // report: wait stalls 1.2 % of the samples, on @P2 MOV R2 / R5 0.24 % each and the BRA). The
    // copies stay two tiles ahead; the buffers are used in the same order, one more of them.
    // Technique: our own ccws (--stages 4) and CUTLASS's multistage pipeline (BSD-3). UNVERIFIED.
    let nst: u32 = if s.knob & 131072 != 0 { 4 } else { 3 };
    let rs = if s.knob & 16 != 0 { s.bk } else if nst * stage_of(s.bk + 4) <= MAX_SHARED { s.bk + 4 } else { s.bk };
    let stage = stage_of(rs);
    if nst * stage > MAX_SHARED {
        return bad(format!("{}: {nst} buffers of {stage} bytes = {} bytes of shared memory, the most is {MAX_SHARED}", s.name(), nst * stage));
    }
    // Copies a thread makes a tile (a share below 1: the threads of the second half copy what the
    // first half does, the same bytes to the same place).
    let (ca, cb) = (s.bm * s.bk / 4, s.bk * s.bn / 4);
    let (n_a, n_b) = ((ca / THREADS).max(1), (cb / THREADS).max(1));
    let pairs = n_a + n_b;
    // KNOB 2048, THE COPY POINTERS IN R12..R17 (2026-11-30): R12..R15 hold only the setup's row
    // and quad, and R16 / R17 are used only when a tile has fewer than 256 chunks; so with at most
    // 3 pointer pairs and full tiles the pointers move there after the setup and a starts at R24.
    // For 128x256x8 that lets a be read 4 steps at once (LDS.128, g = 4: 250 registers, was 258).
    // Our reference: the earlier champion 128x128x16's g = 4 layout (measured); the card's
    // "Misaligned Register" rule (a multiple of 4 for a 128-bit load) is kept by R24.
    // (2026-11-30, round 2 fix 2) HALF POINTERS: with more than 3 pairs (depth 16: 2 A + 4 B) and
    // even counts, only the first half's pairs are kept; the second half's copies use the same
    // pointers moved on half a tile at the tile's middle (as knob 32768's halves do, measured right
    // on the card). So a by LDS.128 (g = 4) fits depth 16 too.
    let half_ptrs = s.knob & 2048 != 0 && pairs > 3 && n_a % 2 == 0 && n_b % 2 == 0 && pairs / 2 <= 3 && s.knob & 32768 == 0;
    let low_ptrs = s.knob & 2048 != 0 && (pairs <= 3 || half_ptrs) && s.bm * s.bk / 4 >= THREADS && s.bk * s.bn / 4 >= THREADS;
    if s.knob & 2048 != 0 && !low_ptrs {
        return bad(format!("{}: knob 2048 needs at most 3 copy pairs and full tiles", s.name()));
    }
    let low = if low_ptrs { 24 } else { 24 + 2 * pairs };
    let up8 = |v: u32| v.div_ceil(8) * 8;
    let acc_n = s.tm * s.tn;
    // a: g = 4 (one LDS.128, 4 steps of a row) if the registers allow, else g = 2 (LDS.64). b:
    // room for 3 sets as the champion (its accumulators from R120) if it fits, else 2.
    for (g, b_sets) in [(4u32, 3u32), (4, 2), (2, 3), (2, 2)] {
        let a_n = 2 * s.tm * g;
        let areg = if low_ptrs { 24 } else { up8(low).max(32) };
        let breg = up8(areg + a_n);
        let acc = up8(breg + b_sets * s.tn);
        let registers = acc + acc_n + sm70::RESERVED_GPRS;
        if registers <= 255 && s.bk % g == 0 {
            return Ok(Plan { tx, ty, rs, rb, a_bytes: 4 * s.bm * rs, stage, g, n_a, n_b, areg, breg, acc, registers, ptrs: if low_ptrs { 12 } else { 24 }, stages: nst, half_ptrs });
        }
    }
    bad(format!("{}: {} accumulators, more than 255 registers even with LDS.64 for a", s.name(), acc_n))
}

/// The row ends against bank conflicts: for step s, the column order of each row. A row change
/// keeps b and reads a new a and the next row's first accumulator: those in different banks
/// (register % 2, so % 4 too). The step's first FFMA reads a, b and an accumulator: b not in a's
/// bank % 4. The champion's own rule where it applies (g = 4, tn = 8).
fn orders(s: u32, sh: &Shape, a_of: &dyn Fn(u32) -> u32, b_of: &dyn Fn(u32) -> u32, acc_of: &dyn Fn(u32, u32) -> u32, g: u32) -> Vec<Vec<u32>> {
    let tn = sh.tn;
    if g == 4 && tn == 8 {
        let ca = (s % 4 + 2) % 4;
        return (0..sh.tm)
            .map(|i| {
                let (start, end) = if i % 2 == 0 { (ca, ca + 4) } else { (ca + 4, ca) };
                let mut o = alloc::vec![start];
                o.extend((0..8).filter(|&c| c != start && c != end));
                o.push(end);
                o
            })
            .collect();
    }
    let mut out = Vec::new();
    let a0 = a_of(0);
    let mut start = (0..tn).find(|&c| acc_of(0, c) % 2 != a0 % 2 && b_of(c) % 4 != a0 % 4).unwrap_or(0);
    for i in 0..sh.tm {
        let end = if i + 1 < sh.tm {
            let an = a_of(i + 1);
            (0..tn).find(|&c| c != start && acc_of(i + 1, c) % 2 != an % 2).unwrap_or(if start == 0 { 1 } else { 0 })
        } else {
            (0..tn).find(|&c| c != start).unwrap()
        };
        let mut o = alloc::vec![start];
        o.extend((0..tn).filter(|&c| c != start && c != end));
        o.push(end);
        out.push(o);
        start = end;
    }
    out
}

pub fn build(mx: &Matrices, sh: &Shape) -> Result<Built, Error> {
    let p = plan(sh)?;
    let (m, k, n) = (mx.m, mx.k, mx.n);
    let (bm, bn, bk, tm, tn) = (sh.bm, sh.bn, sh.bk, sh.tm, sh.tn);
    let (rs, rb, g, tx) = (p.rs, p.rb, p.g, p.tx);
    if m % bm != 0 || n % bn != 0 || k % bk != 0 || k == 0 {
        return Err(Error::Shape(format!("m {m} a multiple of {bm}, n {n} of {bn}, k {k} of {bk}")));
    }
    let gr = sh.raster.max(1);
    let nb = n / bn;
    if !gr.is_power_of_two() || (m / bm) % gr != 0 || !nb.is_power_of_two() {
        return Err(Error::Shape(format!("raster {gr} must divide the {} block rows (a power of 2); block columns {nb} a power of 2", m / bm)));
    }
    crate::ccws::window("A", mx.a, 4 * m as u64 * k as u64)?;
    crate::ccws::window("B", mx.b, 4 * k as u64 * n as u64)?;
    crate::ccws::window("C", mx.c, 4 * m as u64 * n as u64)?;
    let tiles = k / bk;
    let a_reg = |q: u32, i: u32, kk: u32| (p.areg + tm * g * (q % 2) + g * i + kk) as u8;
    let b_reg = |s: u32, c: u32| (p.breg + tn * (s % 2) + c) as u8;
    let acc = |i: u32, c: u32| (p.acc + tn * i + (c ^ 1)) as u8;
    let (a_lo, a_hi, b_lo, b_hi, c_lo, c_hi) = (mx.a as u32, (mx.a >> 32) as u32, mx.b as u32, (mx.b >> 32) as u32, mx.c as u32, (mx.c >> 32) as u32);
    let mut l: Vec<Inst> = Vec::new();
    // R0 thread, R10 block; R2/R3 block row/column; R4 row0, R5 col0.
    l.push(sm70ops::s2r(0, sm70ops::SV_TID_X).map_err(e)?);
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(e)?);
    if gr > 1 {
        l.push(sm70bits::shr_imm(3, 10, lg(gr), false).map_err(e)?);
        l.push(sm70bits::lop_imm(3, 3, nb - 1, Logic::And).map_err(e)?);
        if sh.knob & 2097152 != 0 {
            // KNOB 2097152, SERPENTINE RASTER (2026-11-30, the agent's idea 8): odd groups of gr
            // block rows run their block columns backwards (column ^ (nb - 1)), so a group starts
            // on the B panels the previous one ended on. The champion reads 4.42 GB from DRAM; the
            // saving is not measured. Only which block computes which tile changes: every sum is
            // the same. Technique: the serpentine order of tiled GEMM schedulers (CUTLASS's
            // swizzles, BSD-3, walk a grid of tiles; the reversal itself is UNVERIFIED there).
            l.push(sm70bits::shr_imm(11, 10, lg(gr * nb), false).map_err(e)?);
            l.push(sm70bits::lop_imm(11, 11, 1, Logic::And).map_err(e)?);
            l.push(sm70fp::imad_imm(11, 11, nb - 2, 11).map_err(e)?); // bit * (nb - 1)
            l.push(sm70bits::lop(3, 3, 11, Logic::Xor).map_err(e)?);
        }
        l.push(sm70bits::shr_imm(2, 10, lg(gr * nb), false).map_err(e)?);
        l.push(sm70ops::shl_imm(2, 2, lg(gr)).map_err(e)?);
        l.push(sm70bits::lop_imm(11, 10, gr - 1, Logic::And).map_err(e)?);
        l.push(sm70ops::iadd3(2, 2, 11).map_err(e)?);
    } else {
        l.push(sm70bits::lop_imm(3, 10, nb - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(2, 10, lg(nb), false).map_err(e)?);
    }
    l.push(sm70ops::shl_imm(4, 2, lg(bm)).map_err(e)?);
    l.push(sm70ops::shl_imm(5, 3, lg(bn)).map_err(e)?);
    // Computing: R6 = wx, R7 = wy. The champion's warp (2 x 16 of 16 x 16): wx = tid % 16,
    // wy = tid / 16; otherwise lane = tid % 32, warp = tid / 32, warps row by row.
    if sh.wc == tx {
        l.push(sm70bits::lop_imm(6, 0, tx - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(7, 0, lg(tx), false).map_err(e)?);
    } else {
        let wcols = tx / sh.wc;
        // R6 = (warp % wcols) * wc + lane % wc; R7 = (warp / wcols) * wr + lane / wc.
        l.push(sm70bits::shr_imm(12, 0, 5, false).map_err(e)?);
        l.push(sm70bits::lop_imm(13, 12, wcols - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::lop_imm(14, 0, sh.wc - 1, Logic::And).map_err(e)?);
        l.push(sm70ops::shl_imm(13, 13, lg(sh.wc)).map_err(e)?);
        l.push(sm70ops::iadd3(6, 13, 14).map_err(e)?);
        l.push(sm70bits::shr_imm(13, 12, lg(wcols), false).map_err(e)?);
        l.push(sm70ops::shl_imm(13, 13, lg(sh.wr)).map_err(e)?);
        l.push(sm70bits::lop_imm(14, 0, 31, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(14, 14, lg(sh.wc), false).map_err(e)?);
        l.push(sm70ops::iadd3(7, 13, 14).map_err(e)?);
    }
    // R10 = A's place, R11 = B's; R8:R9 = C.
    l.push(sm70::mov_imm(10, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(10, 7, tm * 4 * rs, 10).map_err(e)?);
    // KNOB 65536, A's QUADS SWIZZLED (2026-11-30, lighter fix 5): row r of A in shared memory keeps
    // its 16-byte quad q at q ^ ((r / tm) & 1). With warp 4 x 8 a half warp reads two rows tm
    // apart, 8 * rs words apart = the same banks for every rs a multiple of 4 (measured: 25 %
    // excess shared wavefronts, 1611005952 conflicts, occ-20261130-162958); swizzled, the second
    // row's words sit 4 banks on. A thread's rows all have (r / tm) & 1 = wy & 1, so it reads even
    // quads from R3 = place + 16 c and odd quads from R19 = place - 16 c (c = wy & 1; R16 holds
    // the place - 16 c). Technique: CUTLASS / CuTe's XOR swizzle of shared layouts (BSD-3,
    // include/cute/swizzle.hpp); the order of every sum is unchanged. MEASURED 2026-11-30
    // (occ-20261130-163658, 86512 = 20976 + warp 4x8 + this knob): right, 0 differing words;
    // excess shared wavefronts 25 % -> 2 %, 22.1052 TFLOPS at 2.32 GHz, 116.1 M cycles.
    let swz = sh.knob & 65536 != 0;
    // (cclong, 2026-11-30) With knob 2048 the copy pointers take R12..R17, so the swizzle's
    // "place - 16 c" moves from R16 to R18 (free in the loop without knob 32768) and the setup's
    // temporary from R18 to R19 (set again at every tile start).
    let zr: u8 = if sh.knob & 2048 != 0 { 18 } else { 16 };
    let zt: u8 = if zr == 18 { 19 } else { 18 };
    if swz {
        let full = bm * bk / 4 >= THREADS && bk * bn / 4 >= THREADS;
        if !full || sh.knob & 1024 != 0 || (sh.knob & 2048 != 0 && sh.knob & 32768 != 0) || (THREADS / (bk / 4)) % (2 * tm) != 0 || bk < 8 || (sh.knob & 32768 != 0 && (bk / 2) % 8 != 0) {
            return Err(Error::Shape(format!("{}: knob 65536 needs full tiles, depth >= 8, no knob 1024, not 2048 with 32768", sh.name())));
        }
        l.push(sm70bits::lop_imm(zr, 7, 1, Logic::And).map_err(e)?);
        l.push(sm70ops::shl_imm(zr, zr, 4).map_err(e)?);
        l.push(sm70ops::iadd3(10, 10, zr).map_err(e)?);
        l.push(sm70fp::imad_imm(zr, zr, (-2i32) as u32, 10).map_err(e)?);
    }
    // A's load of g steps (offset `q_off` loads in) of row i: the base register and the offset.
    let a_at = |q_off: u32, i: u32| -> (u8, i32) {
        if !swz {
            return (3, (i * 4 * rs + 4 * g * q_off) as i32);
        }
        let (kq, inner) = (g * q_off / 4, g * q_off % 4 * 4);
        (if kq % 2 == 0 { 3 } else { 19 }, (i * 4 * rs + 16 * kq + inner) as i32)
    };
    l.push(sm70::mov_imm(11, p.a_bytes).map_err(e)?);
    l.push(sm70fp::imad_imm(11, 6, 16, 11).map_err(e)?);
    l.push(sm70::mov_imm(8, c_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 4, 4 * n, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 7, 4 * tm * n, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 5, 4, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 6, 16, 8).map_err(e)?);
    l.push(sm70::mov_imm(9, c_hi).map_err(e)?);
    // Copying. A: chunk c = tid' + 256 j (tid' = tid % chunks when a tile has fewer than 256),
    // row c / (bk / 4), quad c % (bk / 4). B: k row c / (bn / 4), column quad c % (bn / 4).
    let (ca, cb) = (bm * bk / 4, bk * bn / 4);
    let (qa, qb) = (bk / 4, bn / 4);
    let ta = if ca < THREADS { ca - 1 } else { THREADS - 1 };
    let tb = if cb < THREADS { cb - 1 } else { THREADS - 1 };
    let rows_j = THREADS / qa;
    let krows_j = THREADS / qb;
    // R12 = A row, R13 = A quad, R14 = B k row, R15 = B column quad.
    let (s12, s14) = (if ta == THREADS - 1 { 0 } else { 16 }, if tb == THREADS - 1 { 0 } else { 17 });
    if s12 != 0 {
        l.push(sm70bits::lop_imm(16, 0, ta, Logic::And).map_err(e)?);
    }
    if s14 != 0 {
        l.push(sm70bits::lop_imm(17, 0, tb, Logic::And).map_err(e)?);
    }
    l.push(sm70bits::shr_imm(12, s12, lg(qa), false).map_err(e)?);
    l.push(sm70bits::lop_imm(13, s12, qa - 1, Logic::And).map_err(e)?);
    l.push(sm70bits::shr_imm(14, s14, lg(qb), false).map_err(e)?);
    l.push(sm70bits::lop_imm(15, s14, qb - 1, Logic::And).map_err(e)?);
    // R20, R21: the thread's A and B places in a buffer.
    l.push(sm70::mov_imm(20, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(20, 12, 4 * rs, 20).map_err(e)?);
    if swz {
        l.push(sm70bits::shr_imm(zt, 12, lg(tm), false).map_err(e)?);
        l.push(sm70bits::lop_imm(zt, zt, 1, Logic::And).map_err(e)?);
        l.push(sm70bits::lop(zt, 13, zt, Logic::Xor).map_err(e)?);
        l.push(sm70fp::imad_imm(20, zt, 16, 20).map_err(e)?);
    } else {
        l.push(sm70fp::imad_imm(20, 13, 16, 20).map_err(e)?);
    }
    l.push(sm70::mov_imm(21, p.a_bytes).map_err(e)?);
    l.push(sm70fp::imad_imm(21, 14, 4 * rb, 21).map_err(e)?);
    l.push(sm70fp::imad_imm(21, 15, 16, 21).map_err(e)?);
    // Pairs: A's j at R24 + 2 j, B's j after them (set up there; with knob 2048 moved to R12 +).
    let pa = |j: u32| (24 + 2 * j) as u8;
    let pb = |j: u32| (24 + 2 * p.n_a + 2 * j) as u8;
    l.push(sm70::mov_imm(24, a_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 4, 4 * k, 24).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 12, 4 * k, 24).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 13, 16, 24).map_err(e)?);
    l.push(sm70::mov_imm(25, a_hi).map_err(e)?);
    for j in 1..p.n_a {
        l.push(sm70ops::iadd3_imm(pa(j), 24, j * rows_j * 4 * k).map_err(e)?);
        l.push(sm70::mov_imm(pa(j) + 1, a_hi).map_err(e)?);
    }
    let b0 = pb(0);
    l.push(sm70::mov_imm(b0, b_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(b0, 14, 4 * n, b0).map_err(e)?);
    l.push(sm70fp::imad_imm(b0, 5, 4, b0).map_err(e)?);
    l.push(sm70fp::imad_imm(b0, 15, 16, b0).map_err(e)?);
    l.push(sm70::mov_imm(b0 + 1, b_hi).map_err(e)?);
    for j in 1..p.n_b {
        l.push(sm70ops::iadd3_imm(pb(j), b0, j * krows_j * 4 * n).map_err(e)?);
        l.push(sm70::mov_imm(pb(j) + 1, b_hi).map_err(e)?);
    }
    let hp = p.half_ptrs;
    let (na_kept, nb_kept) = if hp { (p.n_a / 2, p.n_b / 2) } else { (p.n_a, p.n_b) };
    if p.ptrs != 24 {
        // The kept pairs: A's 0 .. na_kept, then B's 0 .. nb_kept.
        let mut to = p.ptrs;
        for from in (0..na_kept).map(|j| 24 + 2 * j).chain((0..nb_kept).map(|j| 24 + 2 * p.n_a + 2 * j)) {
            for w in 0..2 {
                l.push(sm70fp::mov((to + w) as u8, (from + w) as u8).map_err(e)?);
            }
            to += 2;
        }
    }
    let pa = |j: u32| (p.ptrs + 2 * j) as u8;
    let pb = |j: u32| (p.ptrs + 2 * na_kept + 2 * j) as u8;
    // With half pointers: the second half's copies are moved this far (pointers / places).
    let (pd_ha, d_ha) = (na_kept * rows_j * 4 * k, na_kept * rows_j * 4 * rs);
    let (pd_hb, d_hb) = (nb_kept * krows_j * 4 * n, nb_kept * krows_j * 4 * rb);
    for i in 0..tm {
        for c in 0..tn {
            l.push(sm70::mov_imm(acc(i, c), 0).map_err(e)?);
        }
    }
    l.push(asy::umov_imm(4, 0).map_err(e)?);
    // THE CLOCK KNOBS (2026-11-30). The card runs at its power cap while the kernel runs
    // (nvidia-smi clock event reason 0x4, SW power cap, power.draw.instant up to 190-207 W in every
    // sustained run), and over 45 measured ncu launches the clock fits 3.36 - 1.09 * (1e8 / cycles)
    // - 0.0084 * DRAM % GHz (R2 0.81; + L2 % 0.85; L1 % adds nothing): DRAM and L2 traffic cost
    // clock. BANANADIAL reads 5.06 GB from DRAM for 0.54 GB of A and B; the L2 is 37748736 bytes
    // (ncu device attribute), A's evict_last set with raster 8 is 32 MB of it.
    // KNOB 16384: A's copies evict_last for a fraction 0.75 of the lines, not all (the largest
    // persisting L2 the device reports is 25952256 bytes). KNOB 4096: B's copies evict_normal, not
    // evict_first (a B chunk is read by the 8 row blocks of a group, not all at the same time).
    // The policy words from ptxas 12.4 (createpolicy.fractional, sm_89). UNVERIFIED: which
    // policy the L2 keeps better; the test is the DRAM bytes and the clock in ncu.
    l.push(asy::umov_imm(5, if sh.knob & 16384 != 0 { asy::POLICY_EVICT_LAST_075 } else { asy::POLICY_EVICT_LAST }).map_err(e)?);
    l.push(asy::umov_imm(6, 0).map_err(e)?);
    l.push(asy::umov_imm(7, if sh.knob & 4096 != 0 { asy::POLICY_EVICT_NORMAL } else { asy::POLICY_EVICT_FIRST }).map_err(e)?);
    // The thread's copies of a tile into the buffer at R22 (A) / R23 (B); then the pointer steps.
    let n_copies = p.n_a + p.n_b;
    let nh_copies = na_kept + nb_kept;
    // KNOB 134217728, THE HALF TILE'S SHARED MOVE IN THE COPIES' OFFSET (2026-11-30, GOLDEN fix
    // 3): with half pointers the second half's copies go half a tile on in shared memory; that
    // move (IADD3 R22 / R23 at the tile's middle) is put into those copies' shared offset instead
    // (LDGSTS's 20-bit shared field, sm80async::ldgsts_128; ptxas folds such offsets itself, as
    // this loop's `[R23+0x1000]`). The global pointers still move (their field is 0..0x7FF).
    let sfold = hp && sh.knob & 134217728 != 0;
    let copy = |v: u32| -> Result<Inst, Error> {
        if hp {
            // Copy v is slot v % nh of its half; the second half's registers are moved on.
            let k2 = v % nh_copies;
            let second = sfold && v >= nh_copies;
            return if k2 < na_kept {
                asy::ldgsts_128_policy(22, (k2 * rows_j * 4 * rs + if second { d_ha } else { 0 }) as i32, pa(k2), 0, 4)
            } else {
                let j = k2 - na_kept;
                asy::ldgsts_128_policy(23, (j * krows_j * 4 * rb + if second { d_hb } else { 0 }) as i32, pb(j), 0, 6)
            }
            .map_err(e);
        }
        if v < p.n_a {
            asy::ldgsts_128_policy(22, (v * rows_j * 4 * rs) as i32, pa(v), 0, 4)
        } else {
            let j = v - p.n_a;
            asy::ldgsts_128_policy(23, (j * krows_j * 4 * rb) as i32, pb(j), 0, 6)
        }
        .map_err(e)
    };
    let steps = |l: &mut Vec<Inst>| -> Result<usize, Error> {
        let at = l.len();
        for j in 0..na_kept {
            l.push(sm70ops::iadd3_imm(pa(j), pa(j), (4 * bk).wrapping_sub(if hp { pd_ha } else { 0 })).map_err(e)?);
        }
        for j in 0..nb_kept {
            l.push(sm70ops::iadd3_imm(pb(j), pb(j), (4 * bk * n).wrapping_sub(if hp { pd_hb } else { 0 })).map_err(e)?);
        }
        Ok(at)
    };
    // The middle of a tile's copies (half pointers): places and pointers half a tile on.
    let advance = |l: &mut Vec<Inst>| -> Result<usize, Error> {
        let at = l.len();
        if !sfold {
            l.push(sm70ops::iadd3_imm(22, 22, d_ha).map_err(e)?);
            l.push(sm70ops::iadd3_imm(23, 23, d_hb).map_err(e)?);
        }
        for j in 0..na_kept {
            l.push(sm70ops::iadd3_imm(pa(j), pa(j), pd_ha).map_err(e)?);
        }
        for j in 0..nb_kept {
            l.push(sm70ops::iadd3_imm(pb(j), pb(j), pd_hb).map_err(e)?);
        }
        Ok(at)
    };
    // KNOB 262144, THE SPLIT BARRIER (2026-11-30, third round fix 2): mbarriers instead of the
    // tile's whole-block barrier and DEPBAR. Each of the 4 buffers has a "full" mbarrier (count
    // 256: every thread arrives with ARRIVES.LDGSTSBAR once its copies of the tile have landed)
    // and an "empty" one (count 256: every thread arrives with ATOMS.ARRIVE once its last loads of
    // the buffer have landed, after step bk - 1's first FFMA). A thread waits for "full" before
    // the next tile's first loads and for "empty" before its first copy into a buffer, so no
    // thread waits for the slowest warp at one place. The champion 20976's report: barrier 1.8 %
    // of the stall samples, all on the instruction after BAR. Technique: our own ccws mbarrier
    // path (cfg.mbar, interpreter-tested) and the mbarrier words ptxas 12.4 writes (sm80async),
    // CUTLASS's full / empty pipeline (BSD-3). RUN ON THE CARD 2026-11-30 (occ-20261130-170853,
    // knob 414192, after ARRIVES got RZ + an immediate): right, 0 differing words in 5 repeats;
    // 20.8280 TFLOPS at 2.23 GHz, 118.2 M cycles (115.3 with the barrier), wait stalls 0.057.
    let mbar = sh.knob & 262144 != 0;
    if mbar && !(p.stages == 4 && sh.knob & 256 != 0 && sh.knob & (32768 | 1024) == 0 && !(sh.knob & 65536 != 0 && sh.knob & 2048 != 0) && bm * bk / 4 >= THREADS && bk * bn / 4 >= THREADS) {
        return Err(Error::Shape(format!("{}: knob 262144 needs knobs 131072 and 256, full tiles, no 1024 / 32768, not 65536 with 2048", sh.name())));
    }
    // (cclong, 2026-11-30) THE SPLIT BARRIER WITH KNOB 2048: the copy pointers then take R12..R17,
    // so the mbarriers' registers move: the poll's word and the phase (R12:R13, also ATOMS's pair)
    // to R18:R19, the "empty" address R14 to R248, the arrive's R15 to R249, the "full" address R17
    // to R250 (the accumulators end at R247; the card has R0..R252, sm70::MAX_GPR). Without 2048 the
    // registers, and so the words, are the old ones.
    let mv = mbar && sh.knob & 2048 != 0;
    let (mt, mp, me, ma, mf): (u8, u8, u8, u8, u8) = if mv { (18, 19, 248, 249, 250) } else { (12, 13, 14, 15, 17) };
    if mv && p.acc + sh.tm * sh.tn > 248 {
        return Err(Error::Shape(format!("{}: knob 262144 with 2048 needs the accumulators below R248", sh.name())));
    }
    let (fbar, ebar) = (p.stages * p.stage, p.stages * p.stage + 8 * p.stages);
    // (the poll's LDS, the XOR that waits for it) and the arrives, for their scheduling words.
    let mut polls: Vec<(usize, usize)> = Vec::new();
    let mut arrives: Vec<usize> = Vec::new();
    let mut atoms_at: Vec<usize> = Vec::new();
    // Wait until the mbarrier at [addr + off] has left phase parity pmask (bit 31 of R13).
    // With `skip` Some(p): no wait when predicate p is false (the last tile has no next one).
    let poll = |l: &mut Vec<Inst>, polls: &mut Vec<(usize, usize)>, addr: u8, off: u32, skip: Option<u8>| -> Result<(), Error> {
        if let Some(pr) = skip {
            l.push(sm70ops::bra(16 * 4, Some((pr, true))).map_err(e)?);
        }
        let top = l.len();
        l.push(sm70bits::load_shared_32(mt, Some(addr), (off + 4) as i32).map_err(e)?);
        l.push(sm70bits::lop(mt, mt, mp, Logic::Xor).map_err(e)?);
        l.push(sm70ops::isetp_imm(4, Cmp::Ge, false, mt, 0x8000_0000).map_err(e)?);
        let b = l.len();
        l.push(sm70ops::bra(16 * (top as i32 - b as i32 - 1), Some((4, true))).map_err(e)?);
        polls.push((top, top + 1));
        Ok(())
    };
    let arrive_full = |l: &mut Vec<Inst>, arrives: &mut Vec<usize>, addr: u8, off: u32, pred: Option<u8>| -> Result<(), Error> {
        for _ in 0..4 {
            l.push(asy::never_lds());
        }
        arrives.push(l.len());
        let a = asy::arrives_ldgsts(addr, off as i32).map_err(e)?;
        l.push(match pred { Some(pr) => sm70ops::predicated(a, pr, false).map_err(e)?, None => a });
        l.push(sm70::nop());
        Ok(())
    };
    if mbar {
        // Thread 0 (P3) writes the 8 mbarriers' first states; a barrier before anyone arrives.
        l.push(sm70ops::isetp_imm(3, Cmp::Eq, false, 0, 0).map_err(e)?);
        let [f0, f1] = asy::mbar_init_words(THREADS);
        l.push(sm70::mov_imm(mt, f0).map_err(e)?);
        l.push(sm70::mov_imm(mp, f1).map_err(e)?);
        l.push(sm70::nop());
        for b in 0..p.stages {
            l.push(sm70ops::predicated(sm70bits::store_shared(None, mt, (fbar + 8 * b) as i32, 2).map_err(e)?, 3, false).map_err(e)?);
            l.push(sm70ops::predicated(sm70bits::store_shared(None, mt, (ebar + 8 * b) as i32, 2).map_err(e)?, 3, false).map_err(e)?);
        }
        l.push(crate::sm70sync::bar());
    }
    for t in 0..2 {
        if t < tiles {
            l.push(sm70ops::iadd3_imm(22, 20, t * p.stage).map_err(e)?);
            l.push(sm70ops::iadd3_imm(23, 21, t * p.stage).map_err(e)?);
            for v in 0..n_copies {
                if hp && v == nh_copies {
                    advance(&mut l)?;
                }
                l.push(copy(v)?);
            }
            steps(&mut l)?;
            if mbar {
                arrive_full(&mut l, &mut arrives, 255, fbar + 8 * t, None)?;
            }
        }
        if !mbar {
            l.push(asy::ldgdepbar());
        }
    }
    // R1 = tile, R2 = its buffer (tile % 3), R5 = tile + 2's buffer.
    l.push(sm70::mov_imm(1, 0).map_err(e)?);
    l.push(sm70::mov_imm(2, 0).map_err(e)?);
    // KNOB 67108864, TWO TILES A PASS OVER FOUR BUFFERS (cclong, 2026-11-30): Nuome's golden_ffma
    // says only the address math, counters and syncs can go; the body written out for all 4
    // buffers (42098672) took them but its 146 KB loop stalled on no_instruction (2.80 per issue,
    // occ-20261130-203651). Here the body holds 2 tiles (about 84 KB): a pass's buffers are o and
    // o + 1 (o = 0 or 2, in bytes R2 = o x stage), the next pass's o' = 2 - o (R5 = o' x stage);
    // R248..R251 = R10, R11, R20, R21 + one stage. No buffer index rotates: R2 and R5 flip by XOR
    // once a pass, and the tile counter moves once a pass. Needs 131072 and 256 (and no 1024,
    // 32768, 65536, 262144, 4194304).
    let pair = sh.knob & 67108864 != 0;
    if pair {
        l.push(sm70::mov_imm(5, 2 * p.stage).map_err(e)?);
        for (d, src) in [(248u8, 10u8), (249, 11), (250, 20), (251, 21)] {
            l.push(sm70ops::iadd3_imm(d, src, p.stage).map_err(e)?);
        }
    } else {
        l.push(sm70::mov_imm(5, 2).map_err(e)?);
    }
    let mut lds: Vec<(usize, u8)> = Vec::new();
    // Each step's first FFMA waits for these scoreboards (a mask).
    let mut first: Vec<(usize, u8)> = Vec::new();
    let mut copies_at: Vec<usize> = Vec::new();
    let sb = |s: u32| 1 + (s % 2) as u8;
    let lda = |q: u32, i: u32| { let (r, o) = a_at(q, i); sm70bits::load_shared(a_reg(q, i, 0), Some(r), o, g as u8).map_err(e) };
    let ldb = |s: u32, h: u32| sm70bits::load_shared(b_reg(s, 4 * h), Some(4), (s * 4 * rb + 16 * tx * h) as i32, 4).map_err(e);
    // KNOB 256, THE NEXT TILE'S FIRST LOADS IN THE LAST STEP (2026-11-30): the copies' wait
    // (DEPBAR) and the barrier move from a tile's start to the end of its step bk - 2, and the
    // next tile's step-0 loads are issued in step bk - 1 like any step's loads. The knob-240
    // report: the tile-start NOP 4.69 % of the stall samples (short scoreboard 4.21), the IMAD
    // after the barrier 2.49 % (barrier 2.02). Technique: CUTLASS MmaMultistage (BSD-3,
    // include/cutlass/gemm/threadblock/mma_multistage.h: cp_async_wait and __syncthreads before
    // the last k-group, whose fragments are then read from the next stage). Safe to reuse a
    // buffer: its last reads are issued before the barrier that precedes the copies into it;
    // ptxas 12.4 gives BAR.SYNC no wait on an earlier LDS's scoreboard, so the barrier orders
    // shared reads issued before it. UNVERIFIED for LDGSTS on the card until the repeat check.
    let prefetch = sh.knob & 256 != 0;
    // KNOB 524288, LOADS OVER MORE ROWS (2026-11-30, improvement 3): with knob 64 a step's loads
    // go to the first FFMA of rows 0 .. tm - 2 (7 rows for tm = 8), not rows 0 .. 3, so two loads
    // stand next to each other less often; the last one is still a row and more before the next
    // step. The champion's dispatch stall (0.149) has no known cause; LDS takes 0.3 % of the
    // dispatch samples. Technique: maxas SGEMM notes (MIT), loads interleaved with the FFMAs.
    // UNVERIFIED: whether it changes dispatch or mio at all.
    let spread: u32 = if sh.knob & 524288 != 0 { (tm - 1).max(1) } else { 4 };
    // KNOB 4194304, THE BARRIER LATER (2026-11-30, the agent's idea 7): with knob 256 the copies'
    // wait and the barrier move from the end of step bk - 2 to step bk - 1 before row LATE_ROW's
    // first FFMA, and the next tile's first loads start there; the slower warp has 2 rows of
    // FFMAs more to catch up. The champion's report: the IADD3 after BAR.SYNC holds 66022
    // barrier samples (1.8 %). Buffer reuse still holds: the barrier still comes after this
    // tile's last loads (issued in step bk - 2) and before the next tile's copies. Technique:
    // CUTLASS MmaMultistage's ordering (BSD-3). UNVERIFIED: the gain; the repeat check covers
    // the buffers.
    const LATE_ROW: u32 = 2;
    let late = sh.knob & 4194304 != 0;
    if late && !(prefetch && sh.knob & 64 != 0 && sh.knob & (1024 | 32768 | 262144) == 0 && tm > LATE_ROW + 1) {
        return Err(Error::Shape(format!("{}: knob 4194304 needs knobs 256 and 64, no 1024 / 32768 / 262144", sh.name())));
    }
    let four = p.stages == 4;
    // A buffer index one on: modulo 3 (IADD, ISETP, @P2 MOV) or with 4 buffers modulo 4 (IADD, AND).
    let rot = |l: &mut Vec<Inst>, r: u8| -> Result<(), Error> {
        l.push(sm70ops::iadd3_imm(r, r, 1).map_err(e)?);
        if four {
            l.push(sm70bits::lop_imm(r, r, 3, Logic::And).map_err(e)?);
        } else {
            l.push(sm70ops::isetp_imm(2, Cmp::Eq, false, r, 3).map_err(e)?);
            l.push(sm70ops::predicated(sm70::mov_imm(r, 0).map_err(e)?, 2, false).map_err(e)?);
        }
        Ok(())
    };
    // KNOB 1024, THREE TILES A PASS (2026-11-30): the loop body written out for buffers 0, 1, 2,
    // so the buffers' places are immediates (no IMAD from R2, no rotation of R2 / R5). The
    // knob-240 report: IMAD 2.71 %, @P2 MOV 1.05 %, BRA 0.49 %, IADD3 1.54 % of the stall
    // samples. A tile count that is not a multiple of 3 leaves after tile 1 or 2 of a pass. The
    // code is 3 times as long: UNVERIFIED against the instruction cache until measured.
    // (cclong, 2026-11-30, Nuome's golden_ffma: the loop's only removable instructions are its
    // address math, counters and syncs) The body is written out for as many tiles as there are
    // buffers (3, or 4 with knob 131072), and when the tile count is a multiple of that, the tile
    // counter moves, is compared and branches once a pass, not once a tile (P1, the copies' guard,
    // compares R1 + u). Without knob 1024 the words are the old ones.
    if pair && !(p.stages == 4 && prefetch && sh.knob & (1024 | 32768 | 65536 | 262144 | 4194304) == 0 && tiles % 2 == 0 && p.acc + sh.tm * sh.tn <= 248) {
        return Err(Error::Shape(format!("{}: knob 67108864 needs 131072 and 256, an even tile count, no 1024 / 32768 / 65536 / 262144 / 4194304", sh.name())));
    }
    let unroll: u32 = if sh.knob & 1024 != 0 { p.stages } else if pair { 2 } else { 1 };
    let whole_passes = unroll > 1 && tiles % unroll == 0;
    if prefetch && ((bk / g) % 2 != 0 || bk < 4) {
        return Err(Error::Shape(format!("{}: knob 256 needs depth >= 4 and an even number of a loads a tile", sh.name())));
    }
    const MOST: usize = 10;
    let top_list = || -> Result<Vec<Inst>, Error> {
        let mut top: Vec<Inst> = Vec::new();
        if sh.knob & 1 != 0 {
            for h in 0..tn / 4 {
                top.push(ldb(0, h)?);
            }
        }
        for i in 0..tm {
            top.push(lda(0, i)?);
        }
        if sh.knob & 1 == 0 {
            for h in 0..tn / 4 {
                top.push(ldb(0, h)?);
            }
        }
        Ok(top)
    };
    let top_n = (tm + tn / 4) as usize;
    // The tile-start loads' scoreboards: with knob 256 the in-step rule (sb(bk), and + 3 for the
    // second half above MOST loads); else the pool below.
    let top_bars: Vec<u8> = if prefetch {
        let half = top_n.div_ceil(2);
        (0..top_n).map(|x| if top_n > MOST && x >= half { sb(bk) + 3 } else { sb(bk) }).collect()
    } else {
        let pool: &[u8] = if top_n > MOST { &[1, 2, 4, 5] } else { &[1] };
        let per = top_n.div_ceil(pool.len());
        (0..top_n).map(|x| pool[x / per]).collect()
    };
    let wait0: u8 = top_bars.iter().fold(0u8, |w, &b| w | 1 << b);
    let mut nop_waits: Vec<(usize, u8)> = Vec::new();
    let mut step_ats: Vec<usize> = Vec::new();
    let mut to_end: Vec<usize> = Vec::new();
    // KNOBS 8388608 / 16777216 / 33554432, THE LOOP'S PLACE IN ITS LINES (2026-11-30, the second
    // research agent's idea 4): 1 + 2 + 4 NOPs before the loop (outside it, so no cost a tile)
    // move the loop by 0..7 instructions in its 128-byte lines. The champion's idle cycles sit on
    // the first instruction of every line (docs/NSIGHT.md), and some line starts are much hotter
    // than others (about 20000 not_selected samples against a median of 4411, agent). Which
    // place is best is UNVERIFIED; the test is the 8 places.
    let pad = (sh.knob >> 23 & 7) as usize;
    for _ in 0..pad {
        l.push(sm70::nop());
    }
    let ltop = l.len();
    if prefetch {
        // Tile 0: its buffer is 0 (R2 = 0).
        if mbar {
            // Tile 0's "full" mbarrier, phase 0.
            l.push(sm70::mov_imm(mp, 0).map_err(e)?);
            l.push(sm70::mov_imm(mf, 0).map_err(e)?);
            poll(&mut l, &mut polls, mf, fbar, None)?;
        } else {
            l.push(asy::depbar_le(1).map_err(e)?);
            l.push(crate::sm70sync::bar());
        }
        l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
        if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
        l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
        for (x, inst) in top_list()?.into_iter().enumerate() {
            lds.push((l.len(), top_bars[x]));
            l.push(inst);
        }
        if sh.knob & 8 == 0 {
            nop_waits.push((l.len(), wait0));
            l.push(sm70::nop());
        }
    }
    // KNOB 32768, A TILE IN TWO HALVES (2026-11-30, the clock fix 2): the steps 0 .. h - 3 of a
    // tile (h = bk / 2) are written once and run twice; each half has its own last two steps
    // (the second half's carry knob 256's barrier and next-tile loads). Between the halves the
    // shared-load bases R3 / R4 move half a tile on, and so do the copy pointers and the copy
    // places R22 / R23, so the copies in the shared steps are the same words in both halves (and
    // half the pointer pairs are used). Measured reason: no_instruction grows with the loop's
    // size, 17.8 KB (depth 8) about 0, 35.3 KB (depth 16) 0.068, about 106 KB (knob 1024) 0.21.
    // A depth-16 tile's loop becomes 12 steps of code instead of 16 (22336 bytes, was 35280).
    // MEASURED 2026-11-30 (occ-20261130-163658, 53744 = 20976 + this knob, vi0os rebuilt and
    // checked): right, 0 differing words in 5 repeats; no_instruction 0.083 (0.068 without),
    // 116.8 M cycles (115.3), 20.8201 TFLOPS at 2.20 GHz. The loop-size reason is not supported
    // by this run (one run); no_instruction's cause is not known. (occ-20261130-162547 measured a
    // stale vi0os.exe and is not a run of this knob.)
    let halves = sh.knob & 32768 != 0;
    if halves {
        let hb = bk / 2;
        if unroll != 1 || hb < 4 || (hb / g) % 2 != 0 || p.n_a % 2 != 0 || p.n_b % 2 != 0 || hb % 2 != 0 {
            return Err(Error::Shape(format!("{}: knob 32768 needs depth >= 8, an even number of a loads a half, even copy counts and no knob 1024", sh.name())));
        }
    }
    let ctop = l.len();
    if halves {
        let hb = bk / 2;
        let (na2, nb2) = (p.n_a / 2, p.n_b / 2);
        let slots: Vec<u32> = (0..na2).chain((0..nb2).map(|j| p.n_a + j)).collect();
        let nh = slots.len() as u32;
        let slot_step = |k: u32| (k * hb / nh + 1).min(if prefetch { hb - 2 } else { hb - 1 });
        let (pd_a, d_a) = (na2 * rows_j * 4 * k, na2 * rows_j * 4 * rs);
        let (pd_b, d_b) = (nb2 * krows_j * 4 * n, nb2 * krows_j * 4 * rb);
        // Tile start, as without halves (rolled loop: R2 / R5 rotate).
        if !prefetch {
            l.push(asy::depbar_le(1).map_err(e)?);
            l.push(crate::sm70sync::bar());
            l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
        if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
            l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
        }
        l.push(sm70fp::imad_imm(22, 5, p.stage, 20).map_err(e)?);
        l.push(sm70fp::imad_imm(23, 5, p.stage, 21).map_err(e)?);
        l.push(sm70ops::isetp_imm(1, Cmp::Lt, false, 1, tiles.saturating_sub(2)).map_err(e)?);
        if !prefetch {
            for (x, inst) in top_list()?.into_iter().enumerate() {
                lds.push((l.len(), top_bars[x]));
                l.push(inst);
            }
            if sh.knob & 8 == 0 {
                nop_waits.push((l.len(), wait0));
                l.push(sm70::nop());
            }
        }
        l.push(sm70::mov_imm(18, 0).map_err(e)?);
        let rows_per_step = tm / g;
        // One step: s is the step in the tile, base 0 or hb (the half whose bases R3 / R4 hold).
        // Returns the scoreboards its loads use (the next step's first FFMA waits for them).
        let emit = |l: &mut Vec<Inst>, lds: &mut Vec<(usize, u8)>, first: &mut Vec<(usize, u8)>, copies_at: &mut Vec<usize>, s: u32, base: u32, wait_in: u8| -> Result<u8, Error> {
            let q = s / g;
            let qb = base / g;
            let mut mine: Vec<(Inst, u8)> = Vec::new();
            if s + 1 < bk {
                for h in 0..tn / 4 {
                    let inst = sm70bits::load_shared(b_reg(s + 1, 4 * h), Some(4), ((s + 1 - base) * 4 * rb + 16 * tx * h) as i32, 4).map_err(e)?;
                    mine.push((inst, sb(s + 1)));
                }
            }
            if q + 1 < bk / g {
                for i in (s % g) * rows_per_step..(s % g + 1) * rows_per_step {
                    let (ar, ao) = a_at(q + 1 - qb, i);
                    let inst = sm70bits::load_shared(a_reg(q + 1, i, 0), Some(ar), ao, g as u8).map_err(e)?;
                    mine.push((inst, sb(s + 1)));
                }
            }
            let next_top = prefetch && s == bk - 1;
            if next_top {
                for (x, inst) in top_list()?.into_iter().enumerate() {
                    mine.push((inst, top_bars[x]));
                }
            }
            let a_of = |i: u32| a_reg(q, i, s % g) as u32;
            let b_of = |c: u32| b_reg(s, c) as u32;
            let acc_of = |i: u32, c: u32| acc(i, c) as u32;
            let ord = orders(s, sh, &a_of, &b_of, &acc_of, g);
            if !next_top && mine.len() > MOST {
                let half = mine.len().div_ceil(2);
                for (x, m) in mine.iter_mut().enumerate() {
                    if x >= half {
                        m.1 += 3;
                    }
                }
            }
            let out = mine.iter().fold(0u8, |w, m| w | 1 << m.1);
            first.push((l.len(), wait_in));
            let mine_n = mine.len();
            let mut placed = 0usize;
            for i in 0..tm {
                for c0 in 0..tn {
                    let c = ord[i as usize][c0 as usize];
                    l.push(sm70fp::ffma(acc(i, c), a_reg(q, i, s % g), b_reg(s, c), acc(i, c)).map_err(e)?);
                    if sh.knob & 64 != 0 {
                        if c0 == 0 && i < spread {
                            let upto = ((i + 1) as usize * mine_n).div_ceil(spread as usize);
                            while placed < upto && !mine.is_empty() {
                                let (inst, bar) = mine.remove(0);
                                lds.push((l.len(), bar));
                                l.push(inst);
                                placed += 1;
                            }
                        }
                    } else if i == 0 && c0 == if sh.knob & 4 != 0 { tn - 1 } else { 0 } {
                        for (inst, bar) in mine.drain(..) {
                            lds.push((l.len(), bar));
                            l.push(inst);
                        }
                    }
                }
                if i == 3 {
                    for k2 in (0..nh).filter(|&k2| slot_step(k2) == s % hb) {
                        copies_at.push(l.len());
                        l.push(sm70ops::predicated(copy(slots[k2 as usize])?, 1, false).map_err(e)?);
                    }
                }
            }
            if prefetch && s == bk - 2 {
                l.push(asy::ldgdepbar());
                l.push(asy::depbar_le(1).map_err(e)?);
                l.push(crate::sm70sync::bar());
                rot(l, 2)?;
                l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
        if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
                l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
            }
            Ok(if s + 1 < bk { out.max(1 << sb(s + 1)) } else { out })
        };
        // The shared steps 0 .. hb - 3. Step 0 waits for the tile start's loads or for the first
        // half's last step's.
        let hstart = l.len();
        let first_at = first.len();
        let mut w = wait0;
        for s in 0..hb - 2 {
            w = emit(&mut l, &mut lds, &mut first, &mut copies_at, s, 0, w)?;
        }
        let w_common = w;
        l.push(sm70ops::isetp_imm(4, Cmp::Eq, false, 18, 1).map_err(e)?);
        let to_b = l.len();
        l.push(sm70::nop());
        // The first half's last two steps; the loads of the second one are the second half's
        // step 0 (bases not yet moved).
        let mut wa = emit(&mut l, &mut lds, &mut first, &mut copies_at, hb - 2, 0, w_common)?;
        wa = emit(&mut l, &mut lds, &mut first, &mut copies_at, hb - 1, 0, wa)?;
        // To the second half: wait for the copies' reads (SB3), move the bases on.
        step_ats.push(l.len());
        l.push(sm70ops::iadd3_imm(22, 22, d_a).map_err(e)?);
        l.push(sm70ops::iadd3_imm(23, 23, d_b).map_err(e)?);
        for j in 0..na2 {
            l.push(sm70ops::iadd3_imm(pa(j), pa(j), pd_a).map_err(e)?);
        }
        for j in 0..nb2 {
            l.push(sm70ops::iadd3_imm(pb(j), pb(j), pd_b).map_err(e)?);
        }
        l.push(sm70ops::iadd3_imm(3, 3, 4 * hb).map_err(e)?);
        if swz { l.push(sm70ops::iadd3_imm(19, 19, 4 * hb).map_err(e)?); }
        l.push(sm70ops::iadd3_imm(4, 4, hb * 4 * rb).map_err(e)?);
        l.push(sm70::mov_imm(18, 1).map_err(e)?);
        l.push(sm70ops::bra(16 * (hstart as i32 - l.len() as i32 - 1), None).map_err(e)?);
        // Step 0 of the shared steps waits for both its comings.
        first[first_at].1 = wait0 | wa;
        // The second half's last two steps.
        let tail_b = l.len();
        l[to_b] = sm70ops::bra(16 * (tail_b as i32 - to_b as i32 - 1), Some((4, false))).map_err(e)?;
        let mut wb = emit(&mut l, &mut lds, &mut first, &mut copies_at, bk - 2, hb, w_common)?;
        wb = emit(&mut l, &mut lds, &mut first, &mut copies_at, bk - 1, hb, wb)?;
        if prefetch {
            // The next tile's step 0 waits for the loads of this tile's last step.
            first[first_at].1 |= wb;
        }
        // Tile end: the pointers one tile on, less the half moved at the middle.
        step_ats.push(l.len());
        for j in 0..na2 {
            l.push(sm70ops::iadd3_imm(pa(j), pa(j), (4 * bk).wrapping_sub(pd_a)).map_err(e)?);
        }
        for j in 0..nb2 {
            l.push(sm70ops::iadd3_imm(pb(j), pb(j), (4 * bk * n).wrapping_sub(pd_b)).map_err(e)?);
        }
        if !prefetch {
            l.push(asy::ldgdepbar());
        }
        for r in if prefetch { &[5u8][..] } else { &[2u8, 5][..] } {
            let r = *r;
            rot(&mut l, r)?;
        }
        l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
        l.push(sm70ops::bra(16 * (ctop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
    }
    for u in 0..if halves { 0 } else { unroll } {
    let fixed = unroll > 1 && !pair;
    if !prefetch {
        l.push(asy::depbar_le(1).map_err(e)?);
        l.push(crate::sm70sync::bar());
        if fixed {
            l.push(sm70ops::iadd3_imm(3, 10, u * p.stage).map_err(e)?);
            l.push(sm70ops::iadd3_imm(4, 11, u * p.stage).map_err(e)?);
        } else {
            l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
        if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
            l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
        }
    }
    if pair {
        // tile t + 2's buffer: the next pass's o' + u.
        l.push(sm70ops::iadd3(22, if u == 0 { 20 } else { 250 }, 5).map_err(e)?);
        l.push(sm70ops::iadd3(23, if u == 0 { 21 } else { 251 }, 5).map_err(e)?);
    } else if fixed {
        l.push(sm70ops::iadd3_imm(22, 20, (u + 2) % p.stages * p.stage).map_err(e)?);
        l.push(sm70ops::iadd3_imm(23, 21, (u + 2) % p.stages * p.stage).map_err(e)?);
    } else {
        l.push(sm70fp::imad_imm(22, 5, p.stage, 20).map_err(e)?);
        l.push(sm70fp::imad_imm(23, 5, p.stage, 21).map_err(e)?);
    }
    l.push(sm70ops::isetp_imm(1, Cmp::Lt, false, 1, if whole_passes { tiles.saturating_sub(2 + u) } else { tiles.saturating_sub(2) }).map_err(e)?);
    if mbar {
        // R14 = 8 * (tile + 2's buffer); R13 = the phase of its "empty" mbarrier that tile - 2's
        // readers complete, ((tile - 2) >> 2) & 1 in bit 31 (tiles 0, 1: parity 1, already left).
        l.push(sm70ops::shl_imm(me, 5, 3).map_err(e)?);
        l.push(sm70ops::iadd3_imm(mp, 1, (-2i32) as u32).map_err(e)?);
        l.push(sm70bits::shr_imm(mp, mp, 2, true).map_err(e)?);
        l.push(sm70bits::lop_imm(mp, mp, 1, Logic::And).map_err(e)?);
        l.push(sm70ops::shl_imm(mp, mp, 31).map_err(e)?);
    }
    // THE RACE OF 2026-11-29: the card let a tile's first FFMA go before the last B loads had
    // landed (b two steps old in step 0). First theory: more than 10 shared loads on one
    // scoreboard (12 or 18 here, the champion's 10). DISPROVEN by measurement: dealing them over
    // SB1, SB2, SB4, SB5 at the tile's start and sb(s) / sb(s) + 3 in a step still raced (793755 /
    // 255072 / 27296 differing words in 20 launches), and shapes with 10 loads raced too. The
    // spreading is kept (it costs nothing and the words are right), but it is not the fix; the
    // fix is the NOP below.
    if !prefetch {
        for (x, inst) in top_list()?.into_iter().enumerate() {
            lds.push((l.len(), top_bars[x]));
            l.push(inst);
        }
    }
    // UNVERIFIED: why the tile's first FFMA's own scoreboard wait does not cover the tile-start
    // loads. Test: ncuhost --repeat-check with knob 8 (no NOP) on 128x256x8, failing (381568);
    // the NOP below passes in all 25 shapes (0 in 5 repeats). The cause is not known.
    // THE RACE'S FIX (2026-11-29, measured): a NOP waits for the tile start's loads before the
    // first FFMA. On the card (128x256x8, ncuhost --repeat-check 10)
    // the tile's first FFMA waiting for itself gave 381568 differing words; a NOP waiting (knob
    // 2), B's loads first (knob 1) or a step's loads after row 0 (knob 4) each gave 0. Why the
    // FFMA's own wait was not enough is not known.
    // (Then 128x128x8 and 64x256x16 w2x16, with 10 loads, raced too: 8192 and 10202 differing
    // words in 5 repeats, 0 with each knob. So the NOP always; knob 8 leaves it out, for the
    // champion's own words.)
    if !prefetch && sh.knob & 8 == 0 {
        nop_waits.push((l.len(), wait0));
        l.push(sm70::nop());
    }
    let mut wait = alloc::vec![0u8; bk as usize];
    wait[0] = wait0;
    // Copy v in step (v * bk) / n_copies + 1 (the champion: 1, 5, 9, 13), after row 3; with
    // knob 256 by step bk - 2, whose end commits them.
    let copy_step = |v: u32| (v * bk / n_copies + 1).min(if prefetch { bk - 2 } else { bk - 1 });
    let rows_per_step = tm / g;
    for s in 0..bk {
        let q = s / g;
        let mut mine: Vec<(Inst, u8)> = Vec::new();
        if s + 1 < bk {
            for h in 0..tn / 4 {
                mine.push((ldb(s + 1, h)?, sb(s + 1)));
            }
        }
        if q + 1 < bk / g {
            for i in (s % g) * rows_per_step..(s % g + 1) * rows_per_step {
                mine.push((lda(q + 1, i)?, sb(s + 1)));
            }
        }
        let next_top = prefetch && s == bk - 1;
        if next_top {
            for (x, inst) in top_list()?.into_iter().enumerate() {
                mine.push((inst, top_bars[x]));
            }
        }
        let a_of = |i: u32| a_reg(q, i, s % g) as u32;
        let b_of = |c: u32| b_reg(s, c) as u32;
        let acc_of = |i: u32, c: u32| acc(i, c) as u32;
        let ord = orders(s, sh, &a_of, &b_of, &acc_of, g);
        if !next_top && mine.len() > MOST {
            let half = mine.len().div_ceil(2);
            for (x, m) in mine.iter_mut().enumerate() {
                if x >= half {
                    m.1 += 3;
                }
            }
        }
        if s + 1 < bk {
            wait[s as usize + 1] = mine.iter().fold(0u8, |w, m| w | 1 << m.1).max(1 << sb(s + 1));
        }
        first.push((l.len(), wait[s as usize]));
        let mine_n = mine.len();
        let mut placed = 0usize;
        // With knob 4194304 the next tile's loads (step bk - 1) start at row LATE_ROW.
        let row0 = if late && next_top { LATE_ROW } else { 0 };
        let spread_here = if late && next_top { spread.min(tm - LATE_ROW) } else { spread };
        for i in 0..tm {
            for c0 in 0..tn {
                if late && s == bk - 1 && i == LATE_ROW && c0 == 0 {
                    l.push(asy::ldgdepbar());
                    l.push(asy::depbar_le(1).map_err(e)?);
                    l.push(crate::sm70sync::bar());
                    rot(&mut l, 2)?;
                    l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
                    if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
                    l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
                }
                let c = ord[i as usize][c0 as usize];
                l.push(sm70fp::ffma(acc(i, c), a_reg(q, i, s % g), b_reg(s, c), acc(i, c)).map_err(e)?);
                if sh.knob & 64 != 0 {
                    // KNOB 64, SHARED LOADS AMONG THE FFMAS (2026-11-30): the step's loads dealt
                    // over the first FFMA of rows 0..3 instead of one burst after row 0's first.
                    // The champion's report: LDS 5.75 % of the instructions, 25.65 % of the stall
                    // samples, mio throttle 11.8 %. Technique: maxas SGEMM notes (MIT,
                    // https://github.com/NervanaSystems/maxas/wiki/SGEMM), loads interleaved
                    // with the FFMAs. Measured on the card (2026-11-30, 128x256x8): right, 0
                    // differing words in 5 repeats; 127.0 M cycles against 139.4, mio throttle
                    // 0.317 -> 0.125, short scoreboard 0.131; at that launch's clock 2.24 GHz.
                    // KNOB 268435456, THE LOADS APART (2026-11-30, GOLDEN fix 2 / 10): the same rows,
                    // but a row's loads at evenly spaced FFMAs of it (columns 0, tn / m, 2 tn / m ..,
                    // m = the most a row takes) instead of one after another after its first FFMA.
                    // GOLDEN's report (occ-20261130-205239): mio throttle on 3 LDS.128 in a row after
                    // the barrier, short scoreboard on steps' first FFMAs 80-130 instructions after
                    // their loads. That the queue makes the wait: UNVERIFIED.
                    let apart = sh.knob & 268435456 != 0;
                    let m_row = mine_n.div_ceil(spread_here as usize).max(1);
                    let stride = ((tn as usize) / m_row).max(1);
                    let slot_here = if apart { (c0 as usize) % stride == 0 && (c0 as usize) / stride < m_row } else { c0 == 0 };
                    if slot_here && i >= row0 && i - row0 < spread_here {
                        let total = mine_n;
                        let upto = ((i - row0 + 1) as usize * total).div_ceil(spread_here as usize);
                        let take = if apart { 1 } else { usize::MAX };
                        let mut n_here = 0;
                        while placed < upto && !mine.is_empty() && n_here < take {
                            let (inst, bar) = mine.remove(0);
                            lds.push((l.len(), bar));
                            l.push(inst);
                            placed += 1;
                            n_here += 1;
                        }
                    }
                } else if i == 0 && c0 == if sh.knob & 4 != 0 { tn - 1 } else { 0 } {
                    for (inst, bar) in mine.drain(..) {
                        lds.push((l.len(), bar));
                        l.push(inst);
                    }
                }
            }
            if i == 3 {
                for v in (0..n_copies).filter(|&v| copy_step(v) == s) {
                    if mbar && v == 0 {
                        poll(&mut l, &mut polls, me, ebar, None)?;
                    }
                    copies_at.push(l.len());
                    l.push(sm70ops::predicated(copy(v)?, 1, false).map_err(e)?);
                    if mbar && v == n_copies - 1 {
                        // ARRIVES takes its address as RZ (or a uniform register) + an immediate,
                        // never a thread's register: ptxas 12.4 writes `@!P1 ARRIVES.LDGSTSBAR.64
                        // [UR6+0x18000]` (0x01800000ff0099b0 / 0x002fe20008000a06); with R14 there
                        // the card raised CUDA error 715, illegal instruction (2026-11-30). So one
                        // ARRIVES a buffer at its constant place, the buffer chosen by P2 (R5 is the
                        // same in every thread). Without copies (the last two tiles) the arrive
                        // completes a phase nobody waits for.
                        // (2026-11-30, the overhead fix) Two "full" mbarriers are enough, by the
                        // tile's parity: tile t + 2 has t's, whose phase every thread saw complete
                        // before tile t began. One ISETP, ptxas's four never-run LDS once, then the
                        // two predicated ARRIVES (one of them runs), then the NOP. Was: 4 mbarriers,
                        // 4 ISETP and 4 pad blocks a tile (414192 at 7ae2054: 118.2 M cycles).
                        l.push(sm70bits::lop_imm(mt, 1, 1, Logic::And).map_err(e)?);
                        l.push(sm70ops::isetp_imm(2, Cmp::Eq, false, mt, 0).map_err(e)?);
                        for _ in 0..4 {
                            l.push(asy::never_lds());
                        }
                        for (b, neg) in [(0u32, false), (1, true)] {
                            arrives.push(l.len());
                            l.push(sm70ops::predicated(asy::arrives_ldgsts(255, (fbar + 8 * b) as i32).map_err(e)?, 2, neg).map_err(e)?);
                        }
                        l.push(sm70::nop());
                    }
                }
            }
            if mbar && s == bk - 1 && i == 0 {
                // This thread's last loads of the buffer have landed (the first FFMA above waited).
                // Into R12:R13 (ptxas 12.4 gives ATOMS.ARRIVE.64 a real pair, R4), on scoreboard
                // 3 (written and read), which the tile's end waits for before R13 is set again.
                atoms_at.push(l.len());
                l.push(asy::atoms_arrive(mt, ma, ebar as i32).map_err(e)?);
            }
        }
        if hp && s == bk / 2 - 1 {
            step_ats.push(advance(&mut l)?);
        }
        if prefetch && mbar && s == bk - 2 {
            // R15 = 8 * this buffer (its "empty" arrive comes in the next step); wait for tile
            // t + 1's "full" mbarrier, (t + 1) % 2, phase ((t + 1) >> 1) & 1, at R17 = 8 * that.
            l.push(sm70ops::shl_imm(ma, 2, 3).map_err(e)?);
            l.push(sm70ops::iadd3_imm(mf, 1, 1).map_err(e)?);
            l.push(sm70bits::lop_imm(mf, mf, 1, Logic::And).map_err(e)?);
            l.push(sm70ops::shl_imm(mf, mf, 3).map_err(e)?);
            l.push(sm70ops::iadd3_imm(mp, 1, 1).map_err(e)?);
            l.push(sm70bits::shr_imm(mp, mp, 1, false).map_err(e)?);
            l.push(sm70bits::lop_imm(mp, mp, 1, Logic::And).map_err(e)?);
            l.push(sm70ops::shl_imm(mp, mp, 31).map_err(e)?);
            l.push(sm70ops::isetp_imm(5, Cmp::Lt, false, 1, tiles - 1).map_err(e)?);
            poll(&mut l, &mut polls, mf, fbar, Some(5))?;
            rot(&mut l, 2)?;
            l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
            if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
            l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
        }
        if prefetch && !mbar && !late && s == bk - 2 {
            // Commit tile t + 2's copies, wait for tile t + 1's, the barrier, then R3 / R4 at
            // tile t + 1's buffer (this tile's last loads were issued in this step).
            l.push(asy::ldgdepbar());
            l.push(asy::depbar_le(1).map_err(e)?);
            l.push(crate::sm70sync::bar());
            if pair {
                // tile t + 1's buffer: o + 1 after the pass's first tile, o' after its second.
                if u == 0 {
                    l.push(sm70ops::iadd3(3, 248, 2).map_err(e)?);
                    l.push(sm70ops::iadd3(4, 249, 2).map_err(e)?);
                } else {
                    l.push(sm70ops::iadd3(3, 10, 5).map_err(e)?);
                    l.push(sm70ops::iadd3(4, 11, 5).map_err(e)?);
                }
            } else if fixed {
                l.push(sm70ops::iadd3_imm(3, 10, (u + 1) % p.stages * p.stage).map_err(e)?);
                l.push(sm70ops::iadd3_imm(4, 11, (u + 1) % p.stages * p.stage).map_err(e)?);
            } else {
                rot(&mut l, 2)?;
                l.push(sm70fp::imad_imm(3, 2, p.stage, 10).map_err(e)?);
        if swz { l.push(sm70fp::imad_imm(19, 2, p.stage, zr).map_err(e)?); }
                l.push(sm70fp::imad_imm(4, 2, p.stage, 11).map_err(e)?);
            }
        }
    }
    step_ats.push(steps(&mut l)?);
    if !prefetch {
        l.push(asy::ldgdepbar());
    }
    if pair {
        if u == 1 {
            l.push(sm70bits::lop_imm(2, 2, 2 * p.stage, Logic::Xor).map_err(e)?);
            l.push(sm70bits::lop_imm(5, 5, 2 * p.stage, Logic::Xor).map_err(e)?);
        }
    } else if !fixed {
        for r in if prefetch { &[5u8][..] } else { &[2u8, 5][..] } {
            let r = *r;
            rot(&mut l, r)?;
        }
    }
    if whole_passes {
        if u + 1 == unroll {
            l.push(sm70ops::iadd3_imm(1, 1, unroll).map_err(e)?);
            l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
            l.push(sm70ops::bra(16 * (ctop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
        }
    } else {
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
    if fixed && u + 1 < unroll {
        // Leave after this tile when it was the last: @P3 skips the branch to the end.
        l.push(sm70ops::isetp_imm(3, Cmp::Lt, false, 1, tiles).map_err(e)?);
        l.push(sm70ops::bra(16, Some((3, false))).map_err(e)?);
        to_end.push(l.len());
        l.push(sm70::nop());
    } else {
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
        l.push(sm70ops::bra(16 * (ctop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
    }
    }
    }
    let cend = l.len();
    // KNOB 8192: C's stores evict-first (STG.E.EF: eviction 84..87 = 0, not 1), as ptxas 12.4
    // writes `st.global.cs` (`STG.E.EF.128`, second word 0x...0c001d04 against 0x...0c101d04):
    // C is written once and should not push A's and B's lines out of the L2. UNVERIFIED.
    let evict_first_c = |mut i: Inst| -> Inst { if sh.knob & 8192 != 0 { i[2] &= !(0xF << 20); } i };
    for &j in &to_end {
        l[j] = sm70ops::bra(16 * (cend as i32 - j as i32 - 1), None).map_err(e)?;
    }
    if prefetch {
        // The loads of the tile after the last are still landing in a's and b's registers.
        nop_waits.push((cend, wait0));
    }
    if sh.knob & 128 != 0 {
        // KNOB 128, STG.E.128 STORES (2026-11-30): a thread's 4 columns c..c+3 are next to each
        // other in C, but in acc(i, c ^ 1) order; 4 MOVs put them in order into a's registers
        // (free after the loop), then one STG.E.128. The champion's report: each STG.E 4 sectors
        // for 1 ideal ("8.0 of the 32 bytes"). Technique as ptxas 12.4 itself does it (MOV /
        // IMAD.MOV into R8..R11, then `STG.E.128 [R2.64+0x10], R8`). Run on the card (2026-11-30,
        // 128x256x8): right, 0 differing words in 5 repeats; 138.3 M cycles against 139.4.
        let t0 = p.areg as u8;
        for i in 0..tm {
            for h in 0..tn / 4 {
                for j in 0..4 {
                    l.push(sm70fp::mov(t0 + j as u8, acc(i, 4 * h + j)).map_err(e)?);
                }
                l.push(sm70::nop());
                let col = h * 4 * tx;
                l.push(evict_first_c(sm70::store_global_128(8, t0, (4 * (n * i + col)) as i32).map_err(e)?));
            }
        }
    } else {
        for i in 0..tm {
            for c in 0..tn {
                l.push(sm70::nop());
                let col = (c % 4) + (c / 4) * 4 * tx;
                l.push(evict_first_c(sm70::store_global_32(8, acc(i, c), (4 * (n * i + col)) as i32).map_err(e)?));
            }
        }
    }
    l.push(sm70::exit());

    crate::sm70timed::apply_reserving(&mut l, 1).map_err(e)?;
    let is = |i: &Inst, op: u32| i[0] & 0xFFF == op;
    let set = |inst: &mut Inst, f: &dyn Fn(&mut sm70sched::Deps)| -> Result<(), Error> {
        let mut d = sm70sched::read(inst[3]);
        f(&mut d);
        sm70sched::apply(inst, &d).map_err(e)
    };
    for j in ltop..cend {
        set(&mut l[j], &|d| { d.wait_mask = 0; })?;
        if is(&l[j], 0x984) {
            set(&mut l[j], &|d| { d.rd_bar = None; d.wr_bar = None; })?;
        }
    }
    for &(j, bar) in &lds {
        set(&mut l[j], &|d| { d.wr_bar = Some(bar); })?;
    }
    for &(j, mask) in first.iter().chain(nop_waits.iter()) {
        set(&mut l[j], &|d| { d.wait_mask = mask; })?;
    }
    for &j in &copies_at {
        set(&mut l[j], &|d| { d.rd_bar = Some(3); d.wr_bar = None; })?;
    }
    for &(ld, x) in &polls {
        set(&mut l[ld], &|d| { d.wr_bar = Some(0); d.rd_bar = None; d.wait_mask = 0; })?;
        set(&mut l[x], &|d| { d.wait_mask = 1 << 0; })?;
    }
    for &a in &arrives {
        set(&mut l[a], &|d| { d.wr_bar = None; d.rd_bar = Some(3); })?;
    }
    for &a in &atoms_at {
        set(&mut l[a], &|d| { d.wr_bar = Some(3); d.rd_bar = Some(3); })?;
    }
    for &step_at in &step_ats {
        set(&mut l[step_at], &|d| { d.wait_mask = 1 << 3; })?;
    }
    // KNOB 512, REUSE OVER A SHARED LOAD (2026-11-30): an FFMA keeps its operand for the next
    // FFMA also when shared loads (knob 64's) stand between them. Our count on the knob-240 code:
    // FFMAs whose register-file reads share a bank (reg % 2) 18 -> 39 of 1024 with knob 64,
    // because a load broke the reuse. Technique: ptxas 12.4 itself (sm_89) sets `.reuse` across
    // an LDS (`FFMA R30, R5.reuse, R9` / `LDS.128` / `FFMA R29, R5, R10`). UNVERIFIED on the card.
    let over_lds = sh.knob & 512 != 0;
    for j in ctop..cend - 1 {
        if !is(&l[j], 0x223) {
            continue;
        }
        let mut n2 = j + 1;
        while over_lds && n2 < cend && is(&l[n2], 0x984) {
            n2 += 1;
        }
        if n2 < cend && is(&l[n2], 0x223) {
            let ra = (l[j][0] >> 24 & 0xFF) == (l[n2][0] >> 24 & 0xFF);
            let rb = (l[j][1] & 0xFF) == (l[n2][1] & 0xFF);
            set(&mut l[j], &|d| { d.reuse_mask |= ra as u8 | (rb as u8) << 1; })?;
        }
    }
    for j in ltop..cend {
        let variable = is(&l[j], 0x984) || is(&l[j], 0xB1D) || is(&l[j], asy::LDGSTS_OPCODE);
        let d = sm70sched::read(l[j][3]);
        if variable || d.delay <= 2 {
            set(&mut l[j], &|d| { d.yld = true; })?;
        }
    }
    if sh.knob & 1048576 != 0 {
        // KNOB 1048576, A SWITCH AT EVERY LINE'S END (2026-11-30, the agent's idea 2): the stay
        // bit cleared on the last instruction of every 128-byte line (index % 8 == 7: the cubin's
        // code is 128-byte aligned). The champion's report: all its no_instruction (3.01 % of the
        // samples) and 33.7 of its 36.7 % not_selected fall on the first instruction of a line,
        // and issue slots busy (88.69 %) is close to 8 / 9: two warps take turns a line at a
        // time, one idle cycle a turn (inferred from the report; the agent's and our own count).
        // Whether asking for the turn at the line's end hides that cycle: UNVERIFIED.
        for j in ltop..cend {
            if j % 8 == 7 {
                set(&mut l[j], &|d| { d.yld = false; })?;
            }
        }
    }
    for inst in l.iter_mut() {
        if is(inst, 0x986) {
            inst[2] &= !(7 << 13);
        }
    }
    crate::sm70sync::finish(&mut l).map_err(e)?;
    asy::finish(&mut l);
    Ok(Built {
        words: l.iter().flat_map(|i| i.iter().copied()).collect(),
        registers: if mv { p.registers.max(mf as u32 + 1 + sm70::RESERVED_GPRS) } else if pair { p.registers.max(251 + 1 + sm70::RESERVED_GPRS) } else { p.registers },
        shared_bytes: p.stages * p.stage + if sh.knob & 262144 != 0 { 16 * p.stages } else { 0 },
        barriers: 1,
        grid: [(m / bm) * (n / bn), 1, 1],
        block: [THREADS, 1, 1],
    })
}
