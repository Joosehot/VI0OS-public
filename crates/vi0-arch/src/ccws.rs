//! EVERY MAN'S RIGHTS: the CCommander with one producer warp (2026-11-29, the owner's plan).
//!
//! A block is 288 threads: warps 0..8 compute (the CCommander's 16 x 16 threads, an 8 x 8 tile
//! each, block tile 128 x 128, depth 16, the tile's 16 steps in a row) and warp 8 only copies.
//! The producer copies each tile of A and B from global to shared memory with LDGSTS (cp.async,
//! no registers), into a ring of `stages` buffers; the computing warps only read shared memory
//! (LDS.128) and multiply-add.
//!
//! Signalling (`named`):
//! - false (step 1 of the plan): one whole-block barrier (BAR.SYNC 0) a tile. The producer waits
//!   for tile j's copies (DEPBAR.LE SB0, stages - 2), meets the computing warps at the barrier
//!   (they have finished tile j - 1), then copies tile j + stages - 1 into tile j - 1's buffer.
//! - true (step 2): named barriers. Barrier 1 "full": the producer arrives (BAR.ARV 1, 288) when
//!   tile j is in shared memory, the computing warps wait for it (BAR.SYNC 1, 288). Barrier 2
//!   "empty": the computing warps arrive when they are done with a buffer (not after the last
//!   tile), the producer waits for it before copying into that buffer again.
//!
//! Shared memory, one buffer: A as [128 rows][20 words] (16 k + 4), so a computing thread reads
//! four steps of one row with one LDS.128; then B as [16 k][132 words] (128 columns + 4), as the
//! CCommander. A buffer is 18688 bytes; 4 buffers are 74752 bytes, above the 48 KB of static
//! shared memory, so the kernel asks for its shared memory at launch (dynamic).
//!
//! The order of each element's sum is the CCommander's (k ascending, one FFMA a step), so the
//! result is bit for bit the processor's `fpmatmul::element`.
//!
//! Kept from the CCommander: fix 13's way (the shared loads' scoreboards pinned, nothing else
//! waited for), the swirl with b's reuse, a's reuse, stay (bit 109) in the loop, the accumulators'
//! register banks, blocks in groups of rows, weak global stores. Run on the card (2026-11-29):
//! right; `--emr --belt --banks --l2` was the champion at 19.8396 (docs/NSIGHT.md).

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::fpkernels::Matrices;
use crate::sm70::{self, Inst};
use crate::sm70bits::{self, Logic};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};
use crate::sm70sched;
use crate::sm80async as asy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Shared buffers in the ring: 2 or 4.
    pub stages: u32,
    /// Named barriers (step 2) instead of one whole-block barrier a tile (step 1).
    pub named: bool,
    /// MBARRIERS instead (the barrier-wait fix of 2026-11-29): each buffer has a "full" mbarrier
    /// (count 32: every producer lane arrives with ARRIVES.LDGSTSBAR once its copies have landed)
    /// and an "empty" one (count 8: lane 0 of each computing warp arrives when its warp is done
    /// with the buffer). A computing warp waits only for its own tile's copies, never for the
    /// other computing warps; the producer only for the buffer it is about to fill. `named` is
    /// then ignored.
    pub mbar: bool,
    /// Blocks in groups of this many block rows (1: none).
    pub raster: u32,
    /// STEP 4, PERSISTENT: Some(blocks): one wave of `blocks` blocks; each takes block tiles from
    /// a counter at C + 4 m n (ATOM.INC with limit tiles + blocks - 1, by thread 256) until it gets
    /// one past the last. Every block's last take is the one past, so a launch takes tiles +
    /// blocks times and the counter wraps back to 0 by itself (the host zeroes it once).
    pub persistent: Option<u32>,
    /// THE INNER BELT (`build_selfcopy`): no producer warp, every warp copies; 3 buffers.
    pub selfcopy: bool,
    /// The inner belt's fragments: the shared loads of step s + ahead (1 or 2) issued in step s.
    pub ahead: u32,
    /// The inner belt: those loads among the step's FFMAs instead of before them.
    pub spread: bool,
    /// The inner belt, THE TILE'S START FIXED (2026-11-29): the barrier (and the DEPBAR before it)
    /// moved from the tile's start into step 12 of the tile before, and the next tile's first
    /// fragments (A's quad 0, B's step 0) loaded in steps 14 and 15, so the tile's first FFMA does
    /// not wait for a whole shared-load latency after a barrier. With the barrier inside a tile a
    /// fast warp may copy while a slow one still reads the tile before, so 4 buffers: tile t + 2's
    /// copies go into tile t - 2's buffer, which every warp has left (they all passed step 12 of
    /// tile t - 1). Needs ahead 1.
    pub prefetch: bool,
    /// The inner belt, ROW ENDS AGAINST BANK CONFLICTS (2026-11-29): at a row change an FFMA keeps
    /// b (reuse) and reads a new a (R32 + .. + kk, kk = step % 4) and the row's first accumulator.
    /// (The swirl and the bank rule: Scott Gray's maxas SGEMM notes,
    /// https://github.com/NervanaSystems/maxas/wiki/SGEMM, MIT; technique only.)
    /// In the swirl rows start at column 0 or 7, so in about half the steps a and that accumulator
    /// are in the same register bank (bank = register % 2, and % 4). Here step s's rows start and
    /// end at columns (kk + 2) % 4 and that + 4 (accumulator (c ^ 1): the other parity than a; b
    /// of the step's first FFMA: not a's bank % 4). The same FFMAs in another order: no
    /// instruction more.
    pub banks: bool,
    /// The inner belt, L2 POLICIES (2026-11-29): A's copies with evict_last (UR4:UR5), B's with
    /// evict_first (UR6:UR7). With raster 8 a group of block rows needs its 8 A panels (32 MB) for
    /// its whole sweep over the columns, while each B panel streams through; DRAM read 6.26 GB
    /// for 0.54 GB of A and B. Four UMOVs at the start; the copies the same instructions.
    pub l2: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Shape(String),
    Encode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(s) => write!(f, "shape: {s}"),
            Error::Encode(s) => write!(f, "encoding: {s}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    /// Shared memory the launch must give (dynamic), bytes.
    pub shared_bytes: u32,
    /// Hardware barriers the code names (for the ELF): the highest number + 1.
    pub barriers: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

pub const THREADS: u32 = 288;
const RS: u32 = 20;
const RB: u32 = 132;
const A_BYTES: u32 = 4 * 128 * RS;
pub const STAGE: u32 = A_BYTES + 4 * 16 * RB;
const FULL: u8 = 1;
const EMPTY: u8 = 2;
// The computing threads' registers.
// Registers are split among the SM's four sub-partitions (16384 each) and a block's 9 warps put 3
// on one of them, so a thread may have at most 16384 / 3 / 32 = 170, rounded down to 168 (ptxas
// 12.4 writes EIATTR_MAXREG_COUNT 0xa8 for .maxntid 288; with 194 the card refused the launch,
// CUDA error 701, 2026-11-29). The computing threads' base registers lie below R12.
const AREG: u32 = 12;
const BREG: u32 = 76;
const ACC: u32 = 92;
pub const MAX_REGISTERS: u32 = 168;

fn e<E: fmt::Display>(x: E) -> Error {
    Error::Encode(format!("{x}"))
}

fn a_reg(q: u32, i: u32, kk: u32) -> u8 {
    (AREG + 32 * (q % 2) + 4 * i + kk) as u8
}
fn b_reg(s: u32, c: u32) -> u8 {
    (BREG + 8 * (s % 2) + c) as u8
}
fn acc(i: u32, c: u32) -> u8 {
    (ACC + 8 * i + (c ^ 1)) as u8
}

pub fn grid(mx: &Matrices, cfg: &Config) -> [u32; 3] {
    [cfg.persistent.unwrap_or((mx.m / 128) * (mx.n / 128)), 1, 1]
}

pub(crate) fn window(what: &str, at: u64, bytes: u64) -> Result<(), Error> {
    if at % 16 != 0 {
        return Err(Error::Shape(format!("{what} at {at:#x} is not 16-byte aligned")));
    }
    if at >> 32 != (at + bytes - 1) >> 32 {
        return Err(Error::Shape(format!("{what} ({at:#x}, {bytes} bytes) crosses a 4 GB boundary: the kernel steps only the low word of its addresses")));
    }
    Ok(())
}

pub fn build(mx: &Matrices, cfg: &Config) -> Result<Built, Error> {
    if cfg.selfcopy {
        return build_selfcopy(mx, cfg);
    }
    let (m, k, n) = (mx.m, mx.k, mx.n);
    let s_n = cfg.stages;
    if !(s_n == 2 || s_n == 4) {
        return Err(Error::Shape(format!("stages {s_n}: 2 or 4")));
    }
    if m % 128 != 0 || n % 128 != 0 || k % 16 != 0 || k == 0 {
        return Err(Error::Shape(format!("m {m} and n {n} multiples of 128, k {k} of 16")));
    }
    let g = cfg.raster.max(1);
    if !g.is_power_of_two() || (m / 128) % g != 0 || !(n / 128).is_power_of_two() {
        return Err(Error::Shape(format!("raster {g} must divide the {} block rows (a power of 2); block columns {} a power of 2", m / 128, n / 128)));
    }
    window("A", mx.a, 4 * m as u64 * k as u64)?;
    window("B", mx.b, 4 * k as u64 * n as u64)?;
    window("C", mx.c, 4 * m as u64 * n as u64)?;
    if 4 * (n as u64 * 7 + 67) > 0x7F_FFFF {
        return Err(Error::Shape(format!("n {n}: the C stores' offsets do not fit")));
    }
    let tiles = k / 16;
    let nb = n / 128;
    let lg = |v: u32| v.trailing_zeros() as u8;
    let (a_lo, a_hi, b_lo, b_hi, c_lo, c_hi) = (mx.a as u32, (mx.a >> 32) as u32, mx.b as u32, (mx.b >> 32) as u32, mx.c as u32, (mx.c >> 32) as u32);
    let mut l: Vec<Inst> = Vec::new();
    let mut patches: Vec<(usize, usize, Option<(u8, bool)>)> = Vec::new();
    // Shared memory after the ring: S "full" mbarriers, S "empty" ones, the slot.
    let fb = s_n * STAGE;
    let eb = fb + 8 * s_n;
    let slot = eb + 8 * s_n;
    let mbar = cfg.mbar;
    // Thread 256 (P3) writes every mbarrier's first state (R12..R15 free here).
    let init_bars = |l: &mut Vec<Inst>| -> Result<(), Error> {
        let [f0, f1] = asy::mbar_init_words(32);
        let [e0, e1] = asy::mbar_init_words(8);
        l.push(sm70::mov_imm(12, f0).map_err(e)?);
        l.push(sm70::mov_imm(13, f1).map_err(e)?);
        l.push(sm70::mov_imm(14, e0).map_err(e)?);
        l.push(sm70::mov_imm(15, e1).map_err(e)?);
        l.push(sm70::nop());
        for s in 0..s_n {
            l.push(sm70ops::predicated(sm70bits::store_shared(None, 12, (fb + 8 * s) as i32, 2).map_err(e)?, 3, false).map_err(e)?);
            l.push(sm70ops::predicated(sm70bits::store_shared(None, 14, (eb + 8 * s) as i32, 2).map_err(e)?, 3, false).map_err(e)?);
        }
        Ok(())
    };
    // A wait for phase parity `pmask` (bit 31) of the mbarrier at [addr]: poll its high word into
    // `tmp` until bit 31 differs. Gives (the poll's LDS, the XOR waiting for it).
    let wait_bar = |l: &mut Vec<Inst>, patches: &mut Vec<(usize, usize, Option<(u8, bool)>)>, addr: u8, pmask: u8, tmp: u8, pred: u8| -> Result<(usize, usize), Error> {
        let top = l.len();
        l.push(sm70bits::load_shared_32(tmp, Some(addr), 4).map_err(e)?);
        l.push(sm70bits::lop(tmp, tmp, pmask, Logic::Xor).map_err(e)?);
        l.push(sm70ops::isetp_imm(pred, Cmp::Ge, false, tmp, 0x8000_0000).map_err(e)?);
        let b = l.len();
        l.push(sm70::nop());
        patches.push((b, top, Some((pred, true))));
        Ok((top, top + 1))
    };
    let mut polls: Vec<(usize, usize)> = Vec::new();
    // Common: R0 thread, R10 block; R2 block row, R3 block column; R4 its first row, R5 its first column.
    l.push(sm70ops::s2r(0, sm70ops::SV_TID_X).map_err(e)?);
    let total = (m / 128) * (n / 128);
    if mbar && cfg.persistent.is_none() {
        l.push(sm70ops::isetp_imm(3, Cmp::Eq, false, 0, 256).map_err(e)?);
        init_bars(&mut l)?;
        l.push(crate::sm70sync::bar());
    }
    let outer = l.len();
    if let Some(blocks) = cfg.persistent {
        if blocks == 0 {
            return Err(Error::Shape("persistent with 0 blocks".into()));
        }
        // Thread 256 takes the next block tile (R10); through the slot after the mbarriers to all.
        let slot = slot as i32;
        let counter = mx.c + 4 * m as u64 * n as u64;
        l.push(sm70::mov_imm(12, counter as u32).map_err(e)?);
        l.push(sm70::mov_imm(13, (counter >> 32) as u32).map_err(e)?);
        l.push(sm70::mov_imm(14, total + blocks - 1).map_err(e)?);
        l.push(sm70ops::isetp_imm(3, Cmp::Eq, false, 0, 256).map_err(e)?);
        l.push(sm70ops::predicated(asy::atom_inc_global_32(10, 12, 0, 14).map_err(e)?, 3, false).map_err(e)?);
        l.push(sm70::nop());
        l.push(sm70ops::predicated(sm70bits::store_shared_32(None, 10, slot).map_err(e)?, 3, false).map_err(e)?);
        l.push(crate::sm70sync::bar());
        if mbar {
            // Everyone is past the last block tile's mbarriers (the barrier above orders their arrives).
            init_bars(&mut l)?;
        }
        l.push(sm70bits::load_shared_32(10, None, slot).map_err(e)?);
        // Everyone has read the slot before thread 256 may write it again.
        l.push(crate::sm70sync::bar());
        l.push(sm70ops::isetp_imm(3, Cmp::Ge, false, 10, total).map_err(e)?);
        l.push(sm70ops::predicated(sm70::exit(), 3, false).map_err(e)?);
    } else {
        l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(e)?);
    }
    if g > 1 {
        l.push(sm70bits::shr_imm(3, 10, lg(g), false).map_err(e)?);
        l.push(sm70bits::lop_imm(3, 3, nb - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(2, 10, lg(g * nb), false).map_err(e)?);
        l.push(sm70ops::shl_imm(2, 2, lg(g)).map_err(e)?);
        l.push(sm70bits::lop_imm(11, 10, g - 1, Logic::And).map_err(e)?);
        l.push(sm70ops::iadd3(2, 2, 11).map_err(e)?);
    } else {
        l.push(sm70bits::lop_imm(3, 10, nb - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(2, 10, lg(nb), false).map_err(e)?);
    }
    l.push(sm70ops::shl_imm(4, 2, 7).map_err(e)?);
    l.push(sm70ops::shl_imm(5, 3, 7).map_err(e)?);
    l.push(sm70::mov_imm(1, 0).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Ge, false, 0, 256).map_err(e)?);
    let to_producer = l.len();
    l.push(sm70::nop());

    // THE COMPUTING WARPS. R6 = thread column wx, R7 = thread row wy; R10 = A's place, R11 = B's.
    l.push(sm70bits::lop_imm(6, 0, 15, Logic::And).map_err(e)?);
    l.push(sm70bits::shr_imm(7, 0, 4, false).map_err(e)?);
    l.push(sm70::mov_imm(10, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(10, 7, 8 * 4 * RS, 10).map_err(e)?);
    l.push(sm70::mov_imm(11, A_BYTES).map_err(e)?);
    l.push(sm70fp::imad_imm(11, 6, 16, 11).map_err(e)?);
    // C: R8:R9 = c + ((row0 + 8 wy) n + col0 + 4 wx) 4.
    l.push(sm70::mov_imm(8, c_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 4, 4 * n, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 7, 32 * n, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 5, 4, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 6, 16, 8).map_err(e)?);
    l.push(sm70::mov_imm(9, c_hi).map_err(e)?);
    if mbar {
        l.push(sm70bits::lop_imm(7, 0, 31, Logic::And).map_err(e)?);
        l.push(sm70ops::isetp_imm(4, Cmp::Eq, false, 7, 0).map_err(e)?);
    }
    for i in 0..8 {
        for c in 0..8 {
            l.push(sm70::mov_imm(acc(i, c), 0).map_err(e)?);
        }
    }
    let ctop = l.len();
    // The tile's buffer: R3 = A's place in it, R4 = B's.
    l.push(sm70bits::lop_imm(2, 1, s_n - 1, Logic::And).map_err(e)?);
    l.push(sm70fp::imad_imm(3, 2, STAGE, 10).map_err(e)?);
    l.push(sm70fp::imad_imm(4, 2, STAGE, 11).map_err(e)?);
    // The first write of R5 each tile (it waits for the last tile's empty arrive's read of R5).
    let mut r5_first: Option<usize> = None;
    let mut atoms_at: Option<usize> = None;
    if mbar {
        // Wait for "full" of this buffer, phase (j / S) & 1: R5 its place, R6 the parity in bit 31.
        r5_first = Some(l.len());
        l.push(sm70::mov_imm(5, fb).map_err(e)?);
        l.push(sm70fp::imad_imm(5, 2, 8, 5).map_err(e)?);
        l.push(sm70bits::shr_imm(6, 1, lg(s_n), false).map_err(e)?);
        l.push(sm70ops::shl_imm(6, 6, 31).map_err(e)?);
        polls.push(wait_bar(&mut l, &mut patches, 5, 6, 7, 1)?);
    } else {
        l.push(if cfg.named { asy::bar_sync(FULL, THREADS).map_err(e)? } else { crate::sm70sync::bar() });
    }
    // (index, scoreboard) of each shared load; (index, scoreboard) of each step's first FFMA.
    let mut lds: Vec<(usize, u8)> = Vec::new();
    let mut first: Vec<(usize, u8)> = Vec::new();
    let sb = |s: u32| 1 + (s % 2) as u8;
    let load_a = |l: &mut Vec<Inst>, lds: &mut Vec<(usize, u8)>, q: u32, i: u32, bar: u8| -> Result<(), Error> {
        lds.push((l.len(), bar));
        l.push(sm70bits::load_shared(a_reg(q, i, 0), Some(3), (i * 4 * RS + 16 * q) as i32, 4).map_err(e)?);
        Ok(())
    };
    let load_b = |l: &mut Vec<Inst>, lds: &mut Vec<(usize, u8)>, s: u32, bar: u8| -> Result<(), Error> {
        for h in 0..2 {
            lds.push((l.len(), bar));
            l.push(sm70bits::load_shared(b_reg(s, 4 * h), Some(4), (s * 4 * RB + 256 * h) as i32, 4).map_err(e)?);
        }
        Ok(())
    };
    for i in 0..8 {
        load_a(&mut l, &mut lds, 0, i, sb(0))?;
    }
    load_b(&mut l, &mut lds, 0, sb(0))?;
    for s in 0..16 {
        let q = s / 4;
        if s + 1 < 16 {
            load_b(&mut l, &mut lds, s + 1, sb(s + 1))?;
        }
        if q + 1 < 4 {
            for i in [2 * (s % 4), 2 * (s % 4) + 1] {
                load_a(&mut l, &mut lds, q + 1, i, sb(s + 1))?;
            }
        }
        first.push((l.len(), sb(s)));
        for i in 0..8 {
            for c0 in 0..8 {
                let c = if i % 2 == 1 { 7 - c0 } else { c0 };
                l.push(sm70fp::ffma(acc(i, c), a_reg(q, i, s % 4), b_reg(s, c), acc(i, c)).map_err(e)?);
            }
        }
    }
    if mbar {
        // Done with the buffer: lane 0 arrives at its "empty" (every load of it has landed: the last
        // step's first FFMA waited for them).
        l.push(sm70::mov_imm(5, eb).map_err(e)?);
        l.push(sm70fp::imad_imm(5, 2, 8, 5).map_err(e)?);
        atoms_at = Some(l.len());
        l.push(sm70ops::predicated(asy::atoms_arrive(255, 5, 0).map_err(e)?, 4, false).map_err(e)?);
    } else if cfg.named {
        // Done with the buffer: arrive at "empty", except after the last tile (nobody waits then).
        l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 1, tiles - 1).map_err(e)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(asy::bar_arv(EMPTY, THREADS).map_err(e)?);
        patches.push((skip, l.len(), Some((1, false))));
    }
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
    l.push(sm70ops::bra(16 * (ctop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
    let cend = l.len();
    for i in 0..8 {
        for c in 0..8 {
            l.push(sm70::nop());
            let col = (c % 4) + (c / 4) * 64;
            l.push(sm70::store_global_32(8, acc(i, c), (4 * (n * i + col)) as i32).map_err(e)?);
        }
    }
    if cfg.persistent.is_some() {
        l.push(sm70ops::bra(16 * (outer as i32 - l.len() as i32 - 1), None).map_err(e)?);
    } else {
        l.push(sm70::exit());
    }

    // THE PRODUCER (warp 8). R6 = lane L; R7 = L / 4, R11 = L % 4.
    let producer = l.len();
    patches.push((to_producer, producer, Some((0, false))));
    l.push(sm70ops::iadd3_imm(6, 0, 256u32.wrapping_neg()).map_err(e)?);
    l.push(sm70bits::shr_imm(7, 6, 2, false).map_err(e)?);
    l.push(sm70bits::lop_imm(11, 6, 3, Logic::And).map_err(e)?);
    // R24: the lane's A place in a buffer (row L / 4, quad L % 4); R25: its B place (column quad L).
    l.push(sm70::mov_imm(24, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 7, 4 * RS, 24).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 11, 16, 24).map_err(e)?);
    l.push(sm70::mov_imm(25, A_BYTES).map_err(e)?);
    l.push(sm70fp::imad_imm(25, 6, 16, 25).map_err(e)?);
    // The lane's A chunks u = 0..16: row row0 + L / 4 + 8 u, k quad L % 4; pairs R32 + 2u.
    l.push(sm70::mov_imm(12, a_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(12, 4, 4 * k, 12).map_err(e)?);
    l.push(sm70fp::imad_imm(12, 7, 4 * k, 12).map_err(e)?);
    l.push(sm70fp::imad_imm(12, 11, 16, 12).map_err(e)?);
    // Its B chunks u = 0..16: k row u, columns col0 + 4 L; pairs R64 + 2u.
    l.push(sm70::mov_imm(13, b_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(13, 5, 4, 13).map_err(e)?);
    l.push(sm70fp::imad_imm(13, 6, 16, 13).map_err(e)?);
    let pa = |u: u32| (32 + 2 * u) as u8;
    let pb = |u: u32| (64 + 2 * u) as u8;
    for u in 0..16 {
        l.push(sm70ops::iadd3_imm(pa(u), 12, u * 32 * k).map_err(e)?);
        l.push(sm70::mov_imm(pa(u) + 1, a_hi).map_err(e)?);
        l.push(sm70ops::iadd3_imm(pb(u), 13, u * 4 * n).map_err(e)?);
        l.push(sm70::mov_imm(pb(u) + 1, b_hi).map_err(e)?);
    }
    // (index of the first pointer step after a batch of copies), for its wait on their reads.
    let mut steps_at: Vec<usize> = Vec::new();
    let copies = |l: &mut Vec<Inst>, steps_at: &mut Vec<usize>, pred: Option<u8>| -> Result<(), Error> {
        let p = |i: Inst| -> Result<Inst, Error> { match pred { Some(q) => sm70ops::predicated(i, q, false).map_err(e), None => Ok(i) } };
        for u in 0..16 {
            l.push(p(asy::ldgsts_128(26, (u * 8 * 4 * RS) as i32, pa(u), 0).map_err(e)?)?);
        }
        for u in 0..16 {
            l.push(p(asy::ldgsts_128(27, (u * 4 * RB) as i32, pb(u), 0).map_err(e)?)?);
        }
        steps_at.push(l.len());
        for u in 0..16 {
            l.push(sm70ops::iadd3_imm(pa(u), pa(u), 64).map_err(e)?);
            l.push(sm70ops::iadd3_imm(pb(u), pb(u), 64 * n).map_err(e)?);
        }
        Ok(())
    };
    let mut arrives_at: Vec<usize> = Vec::new();
    let mut r21_first: Vec<usize> = Vec::new();
    let ptop;
    if mbar {
        // Tile j into buffer j % S: from j = S on, first wait for "empty" of it, phase ((j / S) + 1) & 1
        // (the round of tile j - S); then the copies; then every lane arrives at "full" once they landed.
        // ARRIVES.LDGSTSBAR takes its address only from a uniform register or as a constant (the card
        // raised "illegal instruction", CUDA error 715, for [R21]; ptxas builds a uniform register),
        // so the loop is unrolled S times and buffer u's mbarriers are constants.
        ptop = l.len();
        let mut leave: Vec<usize> = Vec::new();
        for u in 0..s_n {
            if u > 0 {
                l.push(sm70ops::isetp_imm(0, Cmp::Ge, false, 1, tiles).map_err(e)?);
                leave.push(l.len());
                l.push(sm70::nop());
            }
            l.push(sm70ops::iadd3_imm(26, 24, u * STAGE).map_err(e)?);
            l.push(sm70ops::iadd3_imm(27, 25, u * STAGE).map_err(e)?);
            l.push(sm70ops::isetp_imm(2, Cmp::Lt, false, 1, s_n).map_err(e)?);
            let skip = l.len();
            l.push(sm70::nop());
            l.push(sm70bits::shr_imm(22, 1, lg(s_n), false).map_err(e)?);
            l.push(sm70ops::iadd3_imm(22, 22, 1).map_err(e)?);
            l.push(sm70ops::shl_imm(22, 22, 31).map_err(e)?);
            let top = l.len();
            l.push(sm70bits::load_shared_32(23, None, (eb + 8 * u + 4) as i32).map_err(e)?);
            l.push(sm70bits::lop(23, 23, 22, Logic::Xor).map_err(e)?);
            l.push(sm70ops::isetp_imm(1, Cmp::Ge, false, 23, 0x8000_0000).map_err(e)?);
            let b = l.len();
            l.push(sm70::nop());
            patches.push((b, top, Some((1, true))));
            polls.push((top, top + 1));
            patches.push((skip, l.len(), Some((2, false))));
            copies(&mut l, &mut steps_at, None)?;
            for _ in 0..4 {
                l.push(asy::never_lds());
            }
            l.push(asy::arrives_ldgsts(255, (fb + 8 * u) as i32).map_err(e)?);
            l.push(sm70::nop());
            l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
        }
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
        l.push(sm70ops::bra(16 * (ptop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
        for at in leave {
            patches.push((at, l.len(), Some((0, false))));
        }
        // cp.async.wait_all before leaving: every copy has landed.
        l.push(asy::ldgdepbar());
        l.push(asy::depbar_le(0).map_err(e)?);
    } else {
    for t in 0..s_n - 1 {
        if t < tiles {
            l.push(sm70ops::iadd3_imm(26, 24, t * STAGE).map_err(e)?);
            l.push(sm70ops::iadd3_imm(27, 25, t * STAGE).map_err(e)?);
            copies(&mut l, &mut steps_at, None)?;
        }
        l.push(asy::ldgdepbar());
    }
    ptop = l.len();
    if cfg.named {
        // From the second tile on: wait until the computing warps are done with tile j - 1 (so they
        // have passed "full" for tile j - 1: arriving at "full" for tile j cannot fall into that
        // generation; arriving before this wait could, the interpreter found it, threads reversed).
        l.push(sm70ops::isetp_imm(2, Cmp::Eq, false, 1, 0).map_err(e)?);
        let skip = l.len();
        l.push(sm70::nop());
        l.push(asy::bar_sync(EMPTY, THREADS).map_err(e)?);
        patches.push((skip, l.len(), Some((2, false))));
        l.push(asy::depbar_le((s_n - 2) as u8).map_err(e)?);
        l.push(asy::bar_arv(FULL, THREADS).map_err(e)?);
    } else {
        l.push(asy::depbar_le((s_n - 2) as u8).map_err(e)?);
        l.push(crate::sm70sync::bar());
    }
    // Tile j + stages - 1 into buffer (j + stages - 1) % stages, if there is one.
    l.push(sm70ops::iadd3_imm(20, 1, s_n - 1).map_err(e)?);
    l.push(sm70bits::lop_imm(20, 20, s_n - 1, Logic::And).map_err(e)?);
    l.push(sm70fp::imad_imm(26, 20, STAGE, 24).map_err(e)?);
    l.push(sm70fp::imad_imm(27, 20, STAGE, 25).map_err(e)?);
    l.push(sm70ops::isetp_imm(1, Cmp::Lt, false, 1, tiles.saturating_sub(s_n - 1)).map_err(e)?);
    copies(&mut l, &mut steps_at, Some(1))?;
    l.push(asy::ldgdepbar());
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
    l.push(sm70ops::bra(16 * (ptop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
    if cfg.persistent.is_some() {
        l.push(asy::depbar_le(0).map_err(e)?);
    }
    }
    let _ = ptop;
    if cfg.persistent.is_some() {
        // Every copy of this block tile landed (its last groups are empty) before the next one.
        l.push(sm70ops::bra(16 * (outer as i32 - l.len() as i32 - 1), None).map_err(e)?);
    } else {
        l.push(sm70::exit());
    }
    for (at, target, pred) in patches {
        l[at] = sm70ops::bra(16 * (target as i32 - at as i32 - 1), pred).map_err(e)?;
    }

    // Scheduling: NAK's, with scoreboard 0 kept for LDGDEPBAR; then the loops' waits by hand.
    crate::sm70timed::apply_reserving(&mut l, 1).map_err(e)?;
    let is = |i: &Inst, op: u32| i[0] & 0xFFF == op;
    let set = |inst: &mut Inst, f: &dyn Fn(&mut sm70sched::Deps)| -> Result<(), Error> {
        let mut d = sm70sched::read(inst[3]);
        f(&mut d);
        sm70sched::apply(inst, &d).map_err(e)
    };
    // The computing loop: each shared load on its step's scoreboard, each step's first FFMA waits
    // for it, nothing else waits (every load of a tile is waited for by the tile's last step).
    for j in ctop..cend {
        set(&mut l[j], &|d| { d.wait_mask = 0; })?;
        if is(&l[j], 0x984) {
            set(&mut l[j], &|d| { d.rd_bar = None; d.wr_bar = None; })?;
        }
    }
    for &(j, bar) in &lds {
        set(&mut l[j], &|d| { d.wr_bar = Some(bar); })?;
    }
    for &(j, bar) in &first {
        set(&mut l[j], &|d| { d.wait_mask = 1 << bar; })?;
    }
    // Reuse: slot 0 (a) when the next FFMA has the same a, slot 1 (b) when the same b.
    for j in ctop..cend - 1 {
        if is(&l[j], 0x223) && is(&l[j + 1], 0x223) {
            let ra = (l[j][0] >> 24 & 0xFF) == (l[j + 1][0] >> 24 & 0xFF);
            let rb = (l[j][1] & 0xFF) == (l[j + 1][1] & 0xFF);
            set(&mut l[j], &|d| { d.reuse_mask |= ra as u8 | (rb as u8) << 1; })?;
        }
    }
    // Stay (bit 109) in the loop, as ptxas: not on fixed-latency instructions with a delay above 2.
    for j in ctop..cend {
        let variable = is(&l[j], 0x984) || is(&l[j], 0xB1D);
        let d = sm70sched::read(l[j][3]);
        if variable || d.delay <= 2 {
            set(&mut l[j], &|d| { d.yld = true; })?;
        }
    }
    // The producer: every copy reads its registers on scoreboard 1, the first pointer step after a
    // batch waits for it; nothing else waits (the copies' data is waited for by DEPBAR).
    for j in producer..l.len() {
        set(&mut l[j], &|d| { d.wait_mask = 0; })?;
        if is(&l[j], asy::LDGSTS_OPCODE) {
            set(&mut l[j], &|d| { d.rd_bar = Some(1); d.wr_bar = None; })?;
        }
    }
    for &j in &steps_at {
        set(&mut l[j], &|d| { d.wait_mask = 1 << 1; })?;
    }
    // The polls: the LDS on scoreboard 0, the XOR waits for it (scoreboard 0 is only LDGDEPBAR's in
    // the producer warp, which waits for nothing else on it before its last DEPBAR).
    for &(ld, x) in &polls {
        set(&mut l[ld], &|d| { d.wr_bar = Some(0); d.rd_bar = None; d.wait_mask = 0; })?;
        set(&mut l[x], &|d| { d.wait_mask = 1 << 0; })?;
    }
    // The empty arrive reads R5 on scoreboard 3; the next tile's first write of R5 waits for it.
    if let (Some(a), Some(w)) = (atoms_at, r5_first) {
        set(&mut l[a], &|d| { d.wr_bar = None; d.rd_bar = Some(3); d.wait_mask = 0; })?;
        set(&mut l[w], &|d| { d.wait_mask |= 1 << 3; })?;
    }
    // The full arrive reads R21 on scoreboard 3; the next writes of R21 wait for it.
    for &a in &arrives_at {
        set(&mut l[a], &|d| { d.wr_bar = None; d.rd_bar = Some(3); d.wait_mask = 0; })?;
    }
    for &w in &r21_first {
        set(&mut l[w], &|d| { d.wait_mask |= 1 << 3; })?;
    }
    // Weak global stores (fix 11).
    for inst in l.iter_mut() {
        if is(inst, 0x986) {
            inst[2] &= !(7 << 13);
        }
    }
    crate::sm70sync::finish(&mut l).map_err(e)?;
    asy::finish(&mut l);
    let highest = ACC + 63;
    if highest + 1 + sm70::RESERVED_GPRS > MAX_REGISTERS {
        return Err(Error::Shape(format!("{} registers: a 288-thread block allows {MAX_REGISTERS}", highest + 1 + sm70::RESERVED_GPRS)));
    }
    Ok(Built {
        words: l.iter().flat_map(|i| i.iter().copied()).collect(),
        registers: highest + 1 + sm70::RESERVED_GPRS,
        shared_bytes: s_n * STAGE + 16 * s_n + 16,
        barriers: if cfg.named { 3 } else { 1 },
        grid: grid(mx, cfg),
        block: [THREADS, 1, 1],
    })
}

// THE INNER BELT (the owner's plan of 2026-11-29): no producer warp. The CCommander's 8 warps
// (256 threads) each copy their share of tile t + 2 with LDGSTS (4 a thread: 2 of A, 2 of B),
// one every 4 steps in the middle of a step's FFMAs, into a ring of 3 buffers; one whole-block
// barrier a tile (after each thread's DEPBAR for tile t: tile t is in shared memory for all, and
// everyone is done with tile t - 1, whose buffer tile t + 2 fills). The fragments: the shared
// loads of step s + `ahead` (1 or 2) are issued during step s, before its FFMAs or (`spread`)
// among them, into `ahead` + 1 register sets of b (A's next quad as before).
const SC_AREG: u32 = 32;
const SC_BREG: u32 = 96;
const SC_ACC: u32 = 120;

fn build_selfcopy(mx: &Matrices, cfg: &Config) -> Result<Built, Error> {
    let (m, k, n) = (mx.m, mx.k, mx.n);
    let ahead = cfg.ahead;
    if !(ahead == 1 || ahead == 2) {
        return Err(Error::Shape(format!("ahead {ahead}: 1 or 2")));
    }
    let s_n = if cfg.prefetch { 4 } else { 3 };
    if cfg.stages != s_n || cfg.persistent.is_some() || cfg.mbar || cfg.named || (cfg.prefetch && ahead != 1) {
        return Err(Error::Shape("the inner belt has 3 buffers (4 with prefetch, ahead 1) and one whole-block barrier a tile".into()));
    }
    if m % 128 != 0 || n % 128 != 0 || k % 16 != 0 || k == 0 {
        return Err(Error::Shape(format!("m {m} and n {n} multiples of 128, k {k} of 16")));
    }
    let g = cfg.raster.max(1);
    if !g.is_power_of_two() || (m / 128) % g != 0 || !(n / 128).is_power_of_two() {
        return Err(Error::Shape(format!("raster {g} must divide the {} block rows (a power of 2); block columns {} a power of 2", m / 128, n / 128)));
    }
    window("A", mx.a, 4 * m as u64 * k as u64)?;
    window("B", mx.b, 4 * k as u64 * n as u64)?;
    window("C", mx.c, 4 * m as u64 * n as u64)?;
    let tiles = k / 16;
    let nb = n / 128;
    let lg = |v: u32| v.trailing_zeros() as u8;
    let sets = ahead + 1;
    let a_reg = |q: u32, i: u32, kk: u32| (SC_AREG + 32 * (q % 2) + 4 * i + kk) as u8;
    let b_reg = |s: u32, c: u32| (SC_BREG + 8 * (s % sets) + c) as u8;
    let acc = |i: u32, c: u32| (SC_ACC + 8 * i + (c ^ 1)) as u8;
    let (a_lo, a_hi, b_lo, b_hi, c_lo, c_hi) = (mx.a as u32, (mx.a >> 32) as u32, mx.b as u32, (mx.b >> 32) as u32, mx.c as u32, (mx.c >> 32) as u32);
    let mut l: Vec<Inst> = Vec::new();
    // R0 thread, R10 block; R2/R3 block row/column; R4 row0, R5 col0.
    l.push(sm70ops::s2r(0, sm70ops::SV_TID_X).map_err(e)?);
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(e)?);
    if g > 1 {
        l.push(sm70bits::shr_imm(3, 10, lg(g), false).map_err(e)?);
        l.push(sm70bits::lop_imm(3, 3, nb - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(2, 10, lg(g * nb), false).map_err(e)?);
        l.push(sm70ops::shl_imm(2, 2, lg(g)).map_err(e)?);
        l.push(sm70bits::lop_imm(11, 10, g - 1, Logic::And).map_err(e)?);
        l.push(sm70ops::iadd3(2, 2, 11).map_err(e)?);
    } else {
        l.push(sm70bits::lop_imm(3, 10, nb - 1, Logic::And).map_err(e)?);
        l.push(sm70bits::shr_imm(2, 10, lg(nb), false).map_err(e)?);
    }
    l.push(sm70ops::shl_imm(4, 2, 7).map_err(e)?);
    l.push(sm70ops::shl_imm(5, 3, 7).map_err(e)?);
    // Computing: R6 = wx, R7 = wy; R10 = A's place, R11 = B's; R8:R9 = C.
    l.push(sm70bits::lop_imm(6, 0, 15, Logic::And).map_err(e)?);
    l.push(sm70bits::shr_imm(7, 0, 4, false).map_err(e)?);
    l.push(sm70::mov_imm(10, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(10, 7, 8 * 4 * RS, 10).map_err(e)?);
    l.push(sm70::mov_imm(11, A_BYTES).map_err(e)?);
    l.push(sm70fp::imad_imm(11, 6, 16, 11).map_err(e)?);
    l.push(sm70::mov_imm(8, c_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 4, 4 * n, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 7, 32 * n, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 5, 4, 8).map_err(e)?);
    l.push(sm70fp::imad_imm(8, 6, 16, 8).map_err(e)?);
    l.push(sm70::mov_imm(9, c_hi).map_err(e)?);
    // Copying: R12 = tid / 4 (A row), R13 = tid % 4 (k quad), R14 = tid / 32 (B k row), R15 = tid % 32 (column quad).
    l.push(sm70bits::shr_imm(12, 0, 2, false).map_err(e)?);
    l.push(sm70bits::lop_imm(13, 0, 3, Logic::And).map_err(e)?);
    l.push(sm70bits::shr_imm(14, 0, 5, false).map_err(e)?);
    l.push(sm70bits::lop_imm(15, 0, 31, Logic::And).map_err(e)?);
    // R20, R21: the thread's A and B places in a buffer (chunk 1: 64 rows / 8 k rows on).
    l.push(sm70::mov_imm(20, 0).map_err(e)?);
    l.push(sm70fp::imad_imm(20, 12, 4 * RS, 20).map_err(e)?);
    l.push(sm70fp::imad_imm(20, 13, 16, 20).map_err(e)?);
    l.push(sm70::mov_imm(21, A_BYTES).map_err(e)?);
    l.push(sm70fp::imad_imm(21, 14, 4 * RB, 21).map_err(e)?);
    l.push(sm70fp::imad_imm(21, 15, 16, 21).map_err(e)?);
    // Pairs: A R24 (row tid / 4), R26 (64 rows on); B R28 (k row tid / 32), R30 (8 k rows on).
    l.push(sm70::mov_imm(24, a_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 4, 4 * k, 24).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 12, 4 * k, 24).map_err(e)?);
    l.push(sm70fp::imad_imm(24, 13, 16, 24).map_err(e)?);
    l.push(sm70::mov_imm(25, a_hi).map_err(e)?);
    l.push(sm70ops::iadd3_imm(26, 24, 64 * 4 * k).map_err(e)?);
    l.push(sm70::mov_imm(27, a_hi).map_err(e)?);
    l.push(sm70::mov_imm(28, b_lo).map_err(e)?);
    l.push(sm70fp::imad_imm(28, 14, 4 * n, 28).map_err(e)?);
    l.push(sm70fp::imad_imm(28, 5, 4, 28).map_err(e)?);
    l.push(sm70fp::imad_imm(28, 15, 16, 28).map_err(e)?);
    l.push(sm70::mov_imm(29, b_hi).map_err(e)?);
    l.push(sm70ops::iadd3_imm(30, 28, 8 * 4 * n).map_err(e)?);
    l.push(sm70::mov_imm(31, b_hi).map_err(e)?);
    for i in 0..8 {
        for c in 0..8 {
            l.push(sm70::mov_imm(acc(i, c), 0).map_err(e)?);
        }
    }
    if cfg.l2 {
        l.push(asy::umov_imm(4, 0).map_err(e)?);
        l.push(asy::umov_imm(5, asy::POLICY_EVICT_LAST).map_err(e)?);
        l.push(asy::umov_imm(6, 0).map_err(e)?);
        l.push(asy::umov_imm(7, asy::POLICY_EVICT_FIRST).map_err(e)?);
    }
    // The thread's 4 copies of a tile into the buffer at R22 (A) / R23 (B); then the pointer steps.
    let l2 = cfg.l2;
    let copy = |v: u32| -> Result<Inst, Error> {
        let (s, so, g) = match v {
            0 => (22, 0, 24),
            1 => (22, (64 * 4 * RS) as i32, 26),
            2 => (23, 0, 28),
            _ => (23, (8 * 4 * RB) as i32, 30),
        };
        if l2 { asy::ldgsts_128_policy(s, so, g, 0, if v < 2 { 4 } else { 6 }) } else { asy::ldgsts_128(s, so, g, 0) }.map_err(e)
    };
    let steps = |l: &mut Vec<Inst>| -> Result<usize, Error> {
        let at = l.len();
        l.push(sm70ops::iadd3_imm(24, 24, 64).map_err(e)?);
        l.push(sm70ops::iadd3_imm(26, 26, 64).map_err(e)?);
        l.push(sm70ops::iadd3_imm(28, 28, 64 * n).map_err(e)?);
        l.push(sm70ops::iadd3_imm(30, 30, 64 * n).map_err(e)?);
        Ok(at)
    };
    for t in 0..2 {
        if t < tiles {
            l.push(sm70ops::iadd3_imm(22, 20, t * STAGE).map_err(e)?);
            l.push(sm70ops::iadd3_imm(23, 21, t * STAGE).map_err(e)?);
            for v in 0..4 {
                l.push(copy(v)?);
            }
            steps(&mut l)?;
        }
        l.push(asy::ldgdepbar());
    }
    // R1 = tile, R2 = its buffer (tile % S), R5 = tile + 2's buffer.
    l.push(sm70::mov_imm(1, 0).map_err(e)?);
    l.push(sm70::mov_imm(2, 0).map_err(e)?);
    l.push(sm70::mov_imm(5, 2).map_err(e)?);
    let mut lds: Vec<(usize, u8)> = Vec::new();
    let mut first: Vec<(usize, u8)> = Vec::new();
    let mut copies_at: Vec<usize> = Vec::new();
    let sb = |s: u32| 1 + (s % 2) as u8;
    let lda = |q: u32, i: u32| sm70bits::load_shared(a_reg(q, i, 0), Some(3), (i * 4 * RS + 16 * q) as i32, 4).map_err(e);
    let ldb = |s: u32, h: u32| sm70bits::load_shared(b_reg(s, 4 * h), Some(4), (s * 4 * RB + 256 * h) as i32, 4).map_err(e);
    // With prefetch: the next tile's first fragments from its buffer (R16 A, R17 B).
    let lda_next = |i: u32| sm70bits::load_shared(a_reg(0, i, 0), Some(16), (i * 4 * RS) as i32, 4).map_err(e);
    let ldb_next = |h: u32| sm70bits::load_shared(b_reg(0, 4 * h), Some(17), (256 * h) as i32, 4).map_err(e);
    let tile_loads = |l: &mut Vec<Inst>, lds: &mut Vec<(usize, u8)>| -> Result<(), Error> {
        for i in 0..8 {
            lds.push((l.len(), sb(0)));
            l.push(lda(0, i)?);
        }
        for s in 0..ahead {
            for h in 0..2 {
                lds.push((l.len(), sb(s)));
                l.push(ldb(s, h)?);
            }
        }
        Ok(())
    };
    if cfg.prefetch {
        // Tile 0: in shared memory for all, then its first fragments, before the loop.
        l.push(asy::depbar_le(1).map_err(e)?);
        l.push(crate::sm70sync::bar());
        l.push(sm70ops::iadd3_imm(3, 10, 0).map_err(e)?);
        l.push(sm70ops::iadd3_imm(4, 11, 0).map_err(e)?);
        tile_loads(&mut l, &mut lds)?;
    }
    let ctop = l.len();
    if !cfg.prefetch {
        l.push(asy::depbar_le(1).map_err(e)?);
        l.push(crate::sm70sync::bar());
    }
    l.push(sm70fp::imad_imm(3, 2, STAGE, 10).map_err(e)?);
    l.push(sm70fp::imad_imm(4, 2, STAGE, 11).map_err(e)?);
    l.push(sm70fp::imad_imm(22, 5, STAGE, 20).map_err(e)?);
    l.push(sm70fp::imad_imm(23, 5, STAGE, 21).map_err(e)?);
    if cfg.prefetch {
        l.push(sm70ops::iadd3_imm(18, 2, 1).map_err(e)?);
        l.push(sm70bits::lop_imm(18, 18, s_n - 1, Logic::And).map_err(e)?);
        l.push(sm70fp::imad_imm(16, 18, STAGE, 10).map_err(e)?);
        l.push(sm70fp::imad_imm(17, 18, STAGE, 11).map_err(e)?);
    }
    l.push(sm70ops::isetp_imm(1, Cmp::Lt, false, 1, tiles.saturating_sub(2)).map_err(e)?);
    if !cfg.prefetch {
        tile_loads(&mut l, &mut lds)?;
    }
    for s in 0..16 {
        let q = s / 4;
        // This step's loads: B of step s + ahead, and 2 rows of A's next quad (needed at step
        // 4 (q + 1); on the scoreboard of step s + 1, so waited at the latest then).
        let mut mine: Vec<(Inst, u8)> = Vec::new();
        if s + ahead < 16 {
            for h in 0..2 {
                mine.push((ldb(s + ahead, h)?, sb(s + ahead)));
            }
        }
        if q + 1 < 4 {
            for i in [2 * (s % 4), 2 * (s % 4) + 1] {
                mine.push((lda(q + 1, i)?, sb(s + 1)));
            }
        }
        first.push((l.len(), sb(s)));
        for i in 0..8 {
            for c0 in 0..8 {
                let c = if cfg.banks {
                    let ca = (s % 4 + 2) % 4;
                    let (start, end) = if i % 2 == 0 { (ca, ca + 4) } else { (ca + 4, ca) };
                    let middle: Vec<u32> = (0..8).filter(|&c| c != start && c != end).collect();
                    match c0 { 0 => start, 7 => end, _ => middle[c0 as usize - 1] }
                } else if i % 2 == 1 { 7 - c0 } else { c0 };
                l.push(sm70fp::ffma(acc(i, c), a_reg(q, i, s % 4), b_reg(s, c), acc(i, c)).map_err(e)?);
                // Not spread: all of them right after the step's first FFMA (which waits for this
                // step's loads; with ahead 2 step s + 2's share its scoreboard, so they go after it).
                if !cfg.spread && i == 0 && c0 == 0 {
                    for (inst, bar) in mine.drain(..) {
                        lds.push((l.len(), bar));
                        l.push(inst);
                    }
                }
                if cfg.prefetch && i == 0 && c0 == 0 {
                    if s == 12 {
                        // Tile t + 1 is in shared memory for all (each thread's own copies first),
                        // and everyone has left tile t - 1.
                        l.push(asy::depbar_le(0).map_err(e)?);
                        l.push(crate::sm70sync::bar());
                    }
                    // The next tile's first fragments, on the scoreboard of its step 0.
                    if s == 14 {
                        for i2 in 0..4 {
                            lds.push((l.len(), sb(0)));
                            l.push(lda_next(i2)?);
                        }
                    }
                    if s == 15 {
                        for i2 in 4..8 {
                            lds.push((l.len(), sb(0)));
                            l.push(lda_next(i2)?);
                        }
                        for h in 0..2 {
                            lds.push((l.len(), sb(0)));
                            l.push(ldb_next(h)?);
                        }
                    }
                }
            }
            // Spread: one load after each of rows 0, 2, 4, 6.
            if cfg.spread && i % 2 == 0 && !mine.is_empty() {
                let (inst, bar) = mine.remove(0);
                lds.push((l.len(), bar));
                l.push(inst);
            }
            // The copies: one every 4 steps, after row 3.
            if i == 3 && s % 4 == 1 {
                copies_at.push(l.len());
                l.push(sm70ops::predicated(copy(s / 4)?, 1, false).map_err(e)?);
            }
        }
    }
    let step_at = steps(&mut l)?;
    l.push(asy::ldgdepbar());
    // The next buffers: R2 and R5 one on, S back to 0.
    for r in [2u8, 5] {
        l.push(sm70ops::iadd3_imm(r, r, 1).map_err(e)?);
        l.push(sm70ops::isetp_imm(2, Cmp::Eq, false, r, s_n).map_err(e)?);
        l.push(sm70ops::predicated(sm70::mov_imm(r, 0).map_err(e)?, 2, false).map_err(e)?);
    }
    l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(e)?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, tiles).map_err(e)?);
    l.push(sm70ops::bra(16 * (ctop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(e)?);
    let cend = l.len();
    for i in 0..8 {
        for c in 0..8 {
            l.push(sm70::nop());
            let col = (c % 4) + (c / 4) * 64;
            l.push(sm70::store_global_32(8, acc(i, c), (4 * (n * i + col)) as i32).map_err(e)?);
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
    for j in ctop..cend {
        set(&mut l[j], &|d| { d.wait_mask = 0; })?;
        if is(&l[j], 0x984) {
            set(&mut l[j], &|d| { d.rd_bar = None; d.wr_bar = None; })?;
        }
    }
    for &(j, bar) in &lds {
        set(&mut l[j], &|d| { d.wr_bar = Some(bar); })?;
    }
    for &(j, bar) in &first {
        set(&mut l[j], &|d| { d.wait_mask = 1 << bar; })?;
    }
    // The copies read their registers on scoreboard 3; the pointer steps after the tile wait for it.
    for &j in &copies_at {
        set(&mut l[j], &|d| { d.rd_bar = Some(3); d.wr_bar = None; })?;
    }
    set(&mut l[step_at], &|d| { d.wait_mask = 1 << 3; })?;
    for j in ctop..cend - 1 {
        if is(&l[j], 0x223) && is(&l[j + 1], 0x223) {
            let ra = (l[j][0] >> 24 & 0xFF) == (l[j + 1][0] >> 24 & 0xFF);
            let rb = (l[j][1] & 0xFF) == (l[j + 1][1] & 0xFF);
            set(&mut l[j], &|d| { d.reuse_mask |= ra as u8 | (rb as u8) << 1; })?;
        }
    }
    for j in ctop..cend {
        let variable = is(&l[j], 0x984) || is(&l[j], 0xB1D) || is(&l[j], asy::LDGSTS_OPCODE);
        let d = sm70sched::read(l[j][3]);
        if variable || d.delay <= 2 {
            set(&mut l[j], &|d| { d.yld = true; })?;
        }
    }
    for inst in l.iter_mut() {
        if is(inst, 0x986) {
            inst[2] &= !(7 << 13);
        }
    }
    crate::sm70sync::finish(&mut l).map_err(e)?;
    asy::finish(&mut l);
    let highest = SC_ACC + 63;
    Ok(Built {
        words: l.iter().flat_map(|i| i.iter().copied()).collect(),
        registers: highest + 1 + sm70::RESERVED_GPRS,
        shared_bytes: s_n * STAGE,
        barriers: 1,
        grid: [(m / 128) * (n / 128), 1, 1],
        block: [256, 1, 1],
    })
}
