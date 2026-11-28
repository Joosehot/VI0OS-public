//! The Sniper Gun: the successor of `crate::champmm` with a "belt" that keeps the snipers fed.
//! Everything of champmm is kept (register tile, transposed A in shared memory, 128-bit loads,
//! groups of `group` steps, the fixed order of `crate::fpmatmul::element(.., 1, ..)`, the stage
//! timing, `sm70timed::apply` then `sm70sync::finish`). New: `stages` (2 or 3 shared buffers; with
//! 3 the chunks of two tiles are in flight at once) and `pad` (extra words a shared row against
//! bank conflicts).
//!
//! Facts measured on the card: (a) every instruction champmm uses ran right on the card, and no
//! other is used; (b) a NOP stands right before every store; (c) registers = highest + 1 +
//! `sm70::RESERVED_GPRS`; (d) a load of n words needs an address that is a multiple of 4n bytes and
//! registers starting at a multiple of n (runs 39 and 49); (e) the barrier holds a warp only with
//! `sm70sync::finish`'s word (run 45); (f) a wrong kernel raises nothing: it computes something else.

use alloc::vec::Vec;
use crate::fpkernels::Matrices;
use crate::tilemm::Tile;
pub use crate::champmm::Error;

/// How the kernel is shaped (champmm's fields, plus `stages` and `pad`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// A thread's tile of C in registers: rows 4 or 8, cols 4 or 8.
    pub tile: Tile,
    /// Threads of a block in x and y, each a power of two.
    pub threads: [u32; 2],
    /// Steps of the sum a shared tile: 8, 16 or 32.
    pub depth: u32,
    /// Steps a group: 4 or 8, dividing `depth`.
    pub group: u32,
    /// Shared-memory buffers: 2 (champmm) or 3 (two tiles in flight).
    pub stages: u32,
    /// Extra 32-bit words at the end of every shared row: 0, 1, 2 or 4 (rows must stay 16-byte aligned).
    pub pad: u32,
    /// Stage timing as champmm's.
    pub timed: Option<u64>,
    /// SPLIT COLUMNS against the B reads' bank conflict (tile.cols = 8 only): a thread's 8 columns
    /// are two runs of 4, at 4 wx and at BC / 2 + 4 wx, instead of one run at 8 wx. With 8 wx the
    /// 128-bit B reads of the 8 threads of a quarter warp lie 32 bytes apart, so threads wx and
    /// wx + 4 hit the same banks (a 2-way conflict that padding the rows cannot remove: it lies
    /// within a row); with 4 wx they lie side by side, 128 bytes for 8 threads, no conflict.
    /// Only which thread computes which element changes: every element's sum is the same.
    pub split: bool,
    /// INTERLEAVED LOADS: a group's shared loads are not all sent before its first multiply-add;
    /// step s + 1's values are asked for, then step s's multiply-adds fire, so a multiply-add
    /// waits only for its own step's values (the card tracks a thread's open loads with 6
    /// scoreboards, so with all 32 loads first the first multiply-add waits for most of them:
    /// inferred, not measured). The order of every element's sum is unchanged.
    pub interleave: bool,
    /// FIX 1, BANKS: accumulator (i, c) lives in register acc0 + i * cols + (c XOR 1), so its
    /// register's parity differs from b_c's (b_c lies at breg + s * cols + c, written four at a
    /// time from a multiple of 4): no multiply-add reads all three sources from one bank, if the
    /// banks are the register's number mod 2 (as published for Volta; not measured on this card).
    pub banks: bool,
    /// FIX 2, REUSE: a multiply-add whose next instruction is a multiply-add reading the same a
    /// register in the same (first) source slot gets reuse flag bit 0 (the scheduling word's bits
    /// 122..126, `add_reuse(idx)` in the reference: bit idx for source idx; the reference never
    /// sets it, so its meaning is taken from the reference's layout, not seen in use).
    pub reuse: bool,
    /// FIX 3, PINNED SCOREBOARDS: the 6 global loads of a tile's chunks all count on scoreboard 5
    /// (a scoreboard counts its open loads; the first shared store after the groups waits for it
    /// to be 0); step s's shared loads count on scoreboard s mod 2, and only the first multiply-add
    /// of a step waits, for its own step's; the group loop's branch waits for nothing; the pointer
    /// steps at the group's end wait for scoreboards 0 and 1. Before this NAK's allocation left
    /// the tile's 6 global loads holding the scoreboards through all the groups, so 17 of a
    /// group's 32 shared loads waited before they could be sent, and every branch waited.
    pub pin: bool,
    /// FIX 4, FREE VRAM LOADS (with `pin`): the scheduler left a tile's later global loads
    /// waiting on the scoreboards its own allocation gave the earlier ones (the 6th load waited
    /// on 0x30); with `pin` scoreboard 5 counts all the tile's global loads, so the 6th waited for
    /// the other 5 to come back from VRAM before it was sent (run 57: 1553 cycles a tile in the
    /// ask). With this a global load of an ask waits on scoreboard 5 no more, when nothing before
    /// it that counts on scoreboard 5 can still be open (the instruction before the ask waits on
    /// it, or nothing before uses it); the build fails otherwise.
    pub free_ldg: bool,
    /// FIX 5, STAY (bit 109 set on the groups' multiply-adds): nvdisasm shows a reuse flag only
    /// when bit 109 is set (seen: one bit flipped in a copy of our code), and ptxas sets it on 16
    /// of 20 and 11 of 13 instructions; ours had it on 2 of 799, so the multiply-adds' reuse flags
    /// are taken to do nothing (inferred from the disassembler, not measured on the card).
    pub stay: bool,
    /// FIX 6, B'S STORES WITHOUT BANK CONFLICTS (Nsight Compute, 2026-11-28: the shared stores of
    /// run 55's kernel averaged a 2.7-way conflict): a thread's four words of a B chunk lie side by
    /// side in shared memory, so they go as one STS.128 instead of four STS.32 (8 lanes a phase,
    /// 128 bytes in a row: no conflict). A's stores (transposed, four rows apart) stay STS.32 with
    /// the threads as before; their 2-way conflict stays (a remap of A's threads that removed it,
    /// commit af0f2fe, was slower on the card and was taken out by the owner's word).
    pub stores: bool,
    /// FIX 7, BLOCKS IN GROUPS (for the DRAM: Nsight Compute, 2026-11-28, 46 % DRAM throughput):
    /// 0 keeps the blocks in rows (block b: row b / (n / bc), column b % (n / bc)), so the blocks on
    /// the card at once share one A strip and each reads its own B strip, and every row of blocks
    /// reads all of B again from VRAM. With `raster` = G (a power of two dividing m / br) block b
    /// takes row G (b / (G n / bc)) + b % G and column (b / G) % (n / bc): G rows of blocks go
    /// column by column, so the blocks on the card at once share G A strips and few B strips in
    /// L2. Every element's sum is unchanged (only which block computes which tile).
    pub raster: u32,
    /// FIX 8, A'S STORES WITHOUT BANK CONFLICTS, the threads as before: A's second half of a tile
    /// (k = depth / 2 .. depth - 1) lies 8 words (32 bytes) further in shared memory. A warp's 32
    /// threads store k-quads 0..3 of 8 rows; with rows of 132 words k-quads 0 and 2 (1 and 3) fell
    /// in the same banks (bank = 16 kq + 4 w + row), and now k-quads 2 and 3 are 8 banks on, so
    /// the 32 words lie in 32 banks. The loads read the same values: a lap's pointer step is 32
    /// bytes longer, and one LDS.128 reads one k, so its 4 words keep their alignment and banks.
    /// Needs depth = 2 x group (2 laps a tile) and depth / 4 = 4.
    pub shift_a: bool,
    /// FIX 9, REGISTER PORTS (Huerta et al., arXiv 2503.20481: a register bank has one read port,
    /// so two of an FFMA's sources read from one bank cost a bubble): the multiply-adds of a step
    /// go row by row, odd rows' columns backwards (a swirl), so that a row's first multiply-add
    /// reads the same b as the row before's last and takes it from the reuse cache (reuse flag in
    /// slot 1 on the one before; slot 0 as with `reuse`). Then only a step's first multiply-add
    /// (a and b both new) reads two sources from one bank: 8 of a lap's 512, not 64. Every
    /// element's sum keeps its order. Needs `reuse` and `banks`.
    pub ports: bool,
    /// FIX 10, STAY EVERYWHERE IN THE GROUPS: bit 109 (no yield, the reuse flags kept) on the
    /// group loop's instructions, its shared loads and its counter and branch too, not only on the
    /// multiply-adds as `stay` does; but, as ptxas 12.4 does for sm_89 (seen in a loop it
    /// assembled), not on a fixed-latency instruction whose delay is 3 or more. With bit 109 on
    /// every instruction (the compare's delay of 13 and the counter's of 4 too) the card stopped
    /// the kernel with "Out Of Range Address" on every SM (2026-11-28, commit 51b56fd).
    pub stay_all: bool,
    /// FIX 11, WEAK GLOBAL ACCESSES: the global loads (LDG) and stores (STG) with the memory order
    /// bits 77..79 = 0 (weak), as ptxas 12.4 encodes a plain ld.global / st.global for sm_89
    /// (seen here: weak 0, ld.relaxed.gpu 7), not 7 (STRONG.GPU) as VO's encoders give them. A and
    /// B are written before the launch and C is not read in it, so no ordering is needed.
    pub weak: bool,
    /// TWO FRAGMENT SETS (for occupancy): with interleaved loads step s's values go to register
    /// set s mod 2 (rows + cols registers each) instead of a set of their own for every step of a
    /// group, so a group needs 2 (rows + cols) registers, not group (rows + cols). Step s + 1's
    /// loads are sent before step s's multiply-adds and after step s - 1's, so they overwrite only
    /// values already read. Needs `interleave`.
    pub frag2: bool,
    /// FIX 12, ONE LAP A TILE (for the short-scoreboard stall: Nsight, 2026-11-28, 15.4 % of the
    /// 8-warp kernel's cycles between issues): the tile's depth steps in a row, not depth / group
    /// laps of a loop, so the step after a lap's last is asked during that last step (each lap's
    /// first multiply-add waited for its step's shared loads, sent just before it); only the
    /// tile's first step waits so. The lap counter, compare and branch go. Needs `interleave`,
    /// not the trace.
    pub unroll: bool,
    /// FIX 13, SHORT SCOREBOARD (Nsight, 2026-11-28: 0.446 of the champion's 2.910 cycles between
    /// issues): NAK's allocation let a tile's 5th shared store wait for the 1st's read of its
    /// registers (and the 6th for the 2nd ...), the 4th global load for the 1st's read of its
    /// address, and the pointer steps right after the global loads for their reads; a scoreboard
    /// counts, so none of that is needed. Now all a put's shared stores read on scoreboard 3 and
    /// wait for nothing but the global loads (the first, as with `pin`); all an ask's global loads
    /// read on scoreboard 2 and wait for nothing; the tile loop's pointer steps go after the
    /// multiply-adds (with the stores' address math) and wait for scoreboard 2. The branch before
    /// each ask waits on all six (as it did), so no load writes a register a store still reads.
    /// Needs `pin`, 2 stages.
    pub ssb: bool,
    /// FIX 14, SPREAD SHARED LOADS (for the MIO-throttle stall: Nsight, 2026-11-28, 0.423 of
    /// 2.857 cycles between issues): with `unroll` the next step's shared loads are not sent as
    /// one burst before a step's multiply-adds; the j-th goes after the step's row j of
    /// multiply-adds (rows 0..3 for 8 x 8), as ptxas spaces its LDS among the FFMAs. The last
    /// leaves rows / 2 rows of multiply-adds before the next step needs it. Needs `unroll`.
    pub spread: bool,
    /// FIX 15, THE TILE'S FIRST LOADS EARLY (short scoreboard): the tile's step-0 shared loads and
    /// their pointers go at the tile loop's top, before the tile's global loads, and the branch
    /// that skipped the global loads on the last tile (it waited on all six scoreboards, so it
    /// would have waited for those shared loads too) becomes a predicate on the loads (@P2); the
    /// first global load waits on scoreboard 3 (the shared stores' reads of its registers), which
    /// the branch's wait covered before. Needs `unroll`, `ssb`, 2 stages, not timed.
    pub early: bool,
    /// The launch's register count is at least this (0: what the kernel uses). With a smaller
    /// group the kernel names fewer registers; this keeps the occupancy of a bigger group's
    /// kernel, so that only the loop's length changes.
    pub registers_floor: u32,
    /// TILE-LOOP TRACE (for asking where each tile's time goes; 2 stages, not with `timed`): with
    /// `Some(address)` every warp reads the SM's cycle counter at the points of `TRACE_POINTS` in
    /// every tile, and the warps of every `TRACE_STRIDE`-th block store the readings at `address`:
    /// warp w of sampled block q (block q * TRACE_STRIDE) from word (q * warps + w) * tiles *
    /// words_a_tile, tile after tile (`trace_layout`). A reading is CS2R, a NOP and a store, put in
    /// the code as three NOPs while the kernel is scheduled (so the kernel's own scheduling words
    /// are those of the untraced kernel) and written in after: the store reads its register on
    /// scoreboard 4, and the next reading waits for that.
    pub trace: Option<u64>,
}

/// Every TRACE_STRIDE-th block's warps store their readings.
pub const TRACE_STRIDE: u32 = 128;

/// The readings of one tile, in order. A tile has (depth / group) laps of the group loop, each
/// with the three lap readings; then put, stored, passed.
pub const TRACE_POINTS: [&str; 8] = [
    "tile: the tile's top, after its counter and compare, before the branch that skips the VRAM loads on the last tile",
    "asked: after the VRAM loads (LDG) and their pointer steps",
    "lap: a lap's top, before step 0's shared loads (the address math before the first lap, and the lap counter and branch of the lap before, lie before it)",
    "lds: after step 0's shared loads (LDS)",
    "ffma: after the lap's multiply-adds (the later steps' shared loads lie among them)",
    "put: after the last lap's counter and branch, before the branch that skips the shared stores",
    "stored: after the shared stores (their address math and their wait for the VRAM loads included)",
    "passed: after the barrier",
];

/// (sampled blocks, warps a block, tiles, words a tile, laps a tile).
pub fn trace_layout(mx: &Matrices, cfg: &Config) -> Result<(u32, u32, u32, u32, u32), Error> {
    let x = dims(mx, cfg)?;
    let (blocks, _) = grid(mx, cfg)?;
    let laps = x.d / x.g;
    Ok((blocks[0].div_ceil(TRACE_STRIDE), x.t / 32, x.tiles, 2 + 3 * laps + 3, laps))
}

/// The stages of the timing, as champmm's.
pub const STAGES: [&str; 7] = crate::champmm::STAGES;

/// What `build` gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
    /// Always 1.
    pub barriers: u8,
    pub group_instructions: u32,
    pub group_multiply_adds: u32,
}

/// The shape's numbers: champmm's, plus the padded row strides (words), the A part's size and a buffer's size (bytes).
pub(crate) struct Dims { pub rows: u32, pub cols: u32, pub t: u32, pub br: u32, pub bc: u32, pub d: u32, pub g: u32, pub tiles: u32, pub nb: u32, pub d4: u32, pub c4: u32, pub ca: u32, pub cb: u32, pub sa: u32, pub sb: u32, pub ra: u32, pub rb: u32, pub buf: u32, pub aoff: u32 }

/// Checks a Config against the matrices and gives its numbers.
pub(crate) fn dims(mx: &Matrices, cfg: &Config) -> Result<Dims, Error> {
    let (rows, cols) = (cfg.tile.rows as u32, cfg.tile.cols as u32);
    if !matches!(rows, 4 | 8) || !matches!(cols, 4 | 8) {
        return Err(Error::Tile { rows: cfg.tile.rows, cols: cfg.tile.cols });
    }
    let [w0, w1] = cfg.threads;
    let t64 = w0 as u64 * w1 as u64;
    if w0 == 0 || w1 == 0 || !w0.is_power_of_two() || !w1.is_power_of_two() || t64 > 1024 {
        return Err(Error::Threads { threads: cfg.threads });
    }
    let (d, g) = (cfg.depth, cfg.group);
    if !matches!(d, 8 | 16 | 32) || !matches!(g, 1 | 2 | 4 | 8) || d % g != 0 {
        return Err(Error::Depth { depth: d, group: g });
    }
    let t = t64 as u32;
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
    if !matches!(cfg.stages, 2 | 3) {
        return Err(Error::Depth { depth: d, group: g });
    }
    let (ra, rb) = (br + cfg.pad, bc + cfg.pad);
    if !matches!(cfg.pad, 0 | 1 | 2 | 4) || (4 * ra) % 16 != 0 || (4 * rb) % 16 != 0 {
        return Err(Error::Shape { what: "pad", size: cfg.pad, multiple: 4 });
    }
    let tiles = mx.k / d;
    if cfg.stages == 3 && tiles < 2 {
        return Err(Error::Shape { what: "k", size: mx.k, multiple: 2 * d });
    }
    if cfg.shift_a && (d != 2 * g || d4 != 4) {
        return Err(Error::Depth { depth: d, group: g });
    }
    let aoff = 4 * ra * d + if cfg.shift_a { 32 } else { 0 };
    let buf = aoff + 4 * rb * d;
    let total = 16 + cfg.stages as u64 * buf as u64;
    if total > 49152 {
        return Err(Error::Offset { what: "shared memory", offset: total });
    }
    Ok(Dims { rows, cols, t, br, bc, d, g, tiles, nb: mx.n / bc, d4, c4, ca: br * d / 4 / t, cb: d * bc / 4 / t, sa: t / d4, sb: t / c4, ra, rb, buf, aoff })
}

/// Blocks of C: grid [items, 1, 1], block [threads[0] * threads[1], 1, 1].
pub fn grid(mx: &Matrices, cfg: &Config) -> Result<([u32; 3], [u32; 3]), Error> {
    let x = dims(mx, cfg)?;
    Ok(([(mx.m / x.br) * (mx.n / x.bc), 1, 1], [x.t, 1, 1]))
}

/// 2 * m * k * n.
pub fn operations(mx: &Matrices) -> u64 {
    2 * mx.m as u64 * mx.k as u64 * mx.n as u64
}

/// 16 bytes, then `stages` buffers of 4 * (depth * (BR + pad) + depth * (BC + pad)) bytes.
pub fn shared_bytes(mx: &Matrices, cfg: &Config) -> Result<u32, Error> {
    let x = dims(mx, cfg)?;
    Ok(16 + cfg.stages * x.buf)
}

/// The autotune's Configs for 8192 x 8192 x 8192: only those that build, fit 0x4000 bytes of code
/// (words), registers at most 253 and 48 KiB of shared memory; at most 16, bigger tiles and 3 stages first.
pub fn settings() -> Vec<Config> {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let shapes: [(u8, u8, [u32; 2]); 5] = [(8, 8, [16, 16]), (8, 8, [8, 16]), (8, 4, [16, 16]), (4, 8, [16, 16]), (4, 4, [16, 16])];
    let mut out = Vec::new();
    for (rows, cols, threads) in shapes {
        for stages in [3, 2] {
            for depth in [8, 16] {
                for pad in [4, 0] {
                    let cfg = Config { tile: Tile { rows, cols }, threads, depth, group: 8, stages, pad, timed: None, split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                    if let Ok(b) = build(&mx, &cfg) {
                        if b.words.len() * 4 <= 0x4000 && b.registers <= 253 && b.shared_bytes <= 49152 && out.len() < 16 {
                            out.push(cfg);
                        }
                    }
                }
            }
        }
    }
    out
}

/// The Sniper Gun kernel: champmm's register tile, transposed A, 128-bit loads, groups and stage
/// timing, with `stages` shared buffers (3: the chunks of two tiles in flight, in two register
/// sets, the tile loop unrolled by 2) and `pad` words at the end of every shared row.
/// Facts of the card kept: (a) only instructions champmm uses, all run right on the card;
/// (b) a NOP right before every store; (c) registers = highest + 1 + `sm70::RESERVED_GPRS`;
/// (d) a load of n words at a multiple of 4n bytes into registers from a multiple of n;
/// (e) `sm70timed::apply`, then `sm70sync::finish` (the barrier's word that holds a warp, run 45);
/// (f) a wrong kernel raises nothing: check C with `crate::fpmatmul::element(.., 1, ..)`.
/// Registers as champmm; with 3 stages R2 holds the current buffer's offset, R3 the next one's.
pub fn build(mx: &crate::fpkernels::Matrices, cfg: &Config) -> Result<Built, Error> {
    use crate::sm70::{self, Inst};
use crate::sm70sched;
    use crate::sm70bits::{self, Logic};
    use crate::sm70fp;
    use crate::sm70ops::{self, Cmp};
    use crate::sm70sync;
    use alloc::vec::Vec;
    let x = dims(mx, cfg)?;
    let enc = |e: sm70::Error| Error::Encode(alloc::format!("{e}"));
    let o = |e: sm70ops::Error| Error::Encode(alloc::format!("{e}"));
    let f = |e: sm70fp::Error| Error::Encode(alloc::format!("{e}"));
    let b = |e: sm70bits::Error| Error::Encode(alloc::format!("{e}"));
    if !matches!(cfg.stages, 2 | 3) {
        return Err(Error::Depth { depth: cfg.depth, group: cfg.group });
    }
    let (ra, rb) = (x.br + cfg.pad, x.bc + cfg.pad);
    if !matches!(cfg.pad, 0 | 1 | 2 | 4) || (4 * ra) % 16 != 0 || (4 * rb) % 16 != 0 {
        return Err(Error::Shape { what: "pad", size: cfg.pad, multiple: 4 });
    }
    let crate::fpkernels::Matrices { a, b: bm, c, m, k, n } = *mx;
    if cfg.stages == 3 && x.tiles < 2 {
        return Err(Error::Shape { what: "k", size: k, multiple: 2 * x.d });
    }
    let stages = cfg.stages;
    let (aoff, buf) = (x.aoff, x.buf);
    let base0: u32 = 16;
    let shared = base0 as u64 + stages as u64 * buf as u64;
    if shared > 49152 {
        return Err(Error::Offset { what: "shared memory", offset: shared });
    }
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
        ("c store", 4 * (n6 * (x.rows as u64 - 1) + if cfg.split && x.cols == 8 { x.bc as u64 / 2 + 3 } else { x.cols as u64 - 1 })),
        ("shared", shared + 64),
    ] {
        if offset > 0x7F_FFFF {
            return Err(Error::Offset { what, offset });
        }
    }
    const CHUNK: u32 = 24;
    let set_size = 4 * (x.ca + x.cb);
    let areg = CHUNK + (stages - 1) * set_size;
    if cfg.frag2 && !cfg.interleave {
        return Err(Error::Depth { depth: cfg.depth, group: cfg.group });
    }
    let sets = if cfg.frag2 { 2.min(x.g) } else { x.g };
    let fs = move |s: u32| s % sets;
    let breg = areg + x.rows * sets;
    let acc0 = breg + x.cols * sets;
    let acc_top = acc0 + x.rows * x.cols - 1;
    let accr = move |i: u32, cc: u32| -> u8 { (acc0 + i * x.cols + if cfg.banks { cc ^ 1 } else { cc }) as u8 };
    let timed = cfg.timed.is_some();
    let tracing = cfg.trace.is_some();
    if tracing && (timed || stages != 2) {
        return Err(Error::Depth { depth: cfg.depth, group: cfg.group });
    }
    // The trace's registers: the reading, a scratch, and the store's address (an even pair).
    let (t_now, t_tmp, t_ptr) = ((acc_top + 1) as u8, (acc_top + 2) as u8, ((acc_top + 4) & !1) as u8);
    let highest = if timed { acc_top + 10 } else if tracing { t_ptr as u32 + 1 } else { acc_top };
    if highest > 250 {
        return Err(Error::Registers { highest });
    }
    let stage = |s: u32| (acc_top + 1 + s) as u8;
    let clock = crate::stagetime::Regs { now: (acc_top + 8) as u8, tmp: (acc_top + 9) as u8, minus_last: (acc_top + 10) as u8 };
    let end = |l: &mut Vec<Inst>, s: u32| -> Result<(), Error> {
        if timed {
            crate::stagetime::end(l, clock, stage(s)).map_err(|e| Error::Encode(alloc::format!("{e}")))?;
        }
        Ok(())
    };
    let lg = |v: u32| v.trailing_zeros() as u8;
    let [w0, _] = cfg.threads;
    // Where the asks, the puts and the groups lie in the code (for fixes 2 and 3).
    let mut ask_r: Vec<(usize, usize)> = Vec::new();
    let mut put_r: Vec<(usize, usize)> = Vec::new();
    let mut group_r: Vec<(usize, usize)> = Vec::new();
    // The chunks of a tile asked from the card's memory into register set `set`; the pointers move on a tile.
    let ask = |l: &mut Vec<Inst>, set: u32, steps: bool| -> Result<(), Error> {
        let base = CHUNK + set * set_size;
        for i in 0..x.ca {
            l.push(sm70bits::load_global((base + 4 * i) as u8, 4, (4 * k * x.sa * i) as i32, 4).map_err(b)?);
        }
        for i in 0..x.cb {
            l.push(sm70bits::load_global((base + 4 * (x.ca + i)) as u8, 6, (4 * n * x.sb * i) as i32, 4).map_err(b)?);
        }
        if steps {
            l.push(sm70ops::iadd3_imm(4, 4, 4 * x.d).map_err(o)?);
            l.push(sm70ops::iadd3_imm(6, 6, (4 * x.d).wrapping_mul(n)).map_err(o)?);
        }
        Ok(())
    };
    if cfg.ssb && (!cfg.pin || stages != 2) {
        return Err(Error::Depth { depth: cfg.depth, group: cfg.group });
    }
    let mut moved: Vec<usize> = Vec::new();
    // Register set `set` stored into the buffer whose A and B places are in R22 and R23.
    let put = |l: &mut Vec<Inst>, set: u32| -> Result<(), Error> {
        let base = CHUNK + set * set_size;
        for i in 0..x.ca {
            for w in 0..4 {
                l.push(sm70::nop());
                l.push(sm70bits::store_shared_32(Some(22), (base + 4 * i + w) as u8, (4 * ra * w + 4 * x.sa * i) as i32).map_err(b)?);
            }
        }
        for i in 0..x.cb {
            if cfg.stores {
                l.push(sm70::nop());
                l.push(sm70bits::store_shared(Some(23), (base + 4 * (x.ca + i)) as u8, (4 * rb * x.sb * i) as i32, 4).map_err(b)?);
                continue;
            }
            for w in 0..4 {
                l.push(sm70::nop());
                l.push(sm70bits::store_shared_32(Some(23), (base + 4 * (x.ca + i) + w) as u8, (4 * rb * x.sb * i + 4 * w) as i32).map_err(b)?);
            }
        }
        Ok(())
    };
    // The groups of one tile from the buffer whose places are in R14 and R15: gives the group's instructions.
    // The trace's places: (index, 0 a reading of 3 slots with the store's offset, 1 a pointer step of 1 slot with its bytes).
    let trace_at: core::cell::RefCell<Vec<(usize, u8, i32)>> = core::cell::RefCell::new(Vec::new());
    let stamp = |l: &mut Vec<Inst>, off: i32| {
        if tracing {
            trace_at.borrow_mut().push((l.len(), 0, off));
            l.extend([sm70::nop(), sm70::nop(), sm70::nop()]);
        }
    };
    let bump = |l: &mut Vec<Inst>, bytes: i32| {
        if tracing {
            trace_at.borrow_mut().push((l.len(), 1, bytes));
            l.push(sm70::nop());
        }
    };
    if (cfg.unroll && (!cfg.interleave || tracing)) || (cfg.spread && !cfg.unroll) {
        return Err(Error::Depth { depth: cfg.depth, group: cfg.group });
    }
    let groups = |l: &mut Vec<Inst>, pre: &mut dyn FnMut(&mut Vec<Inst>) -> Result<(), Error>| -> Result<u32, Error> {
        l.push(sm70::mov_imm(16, 0).map_err(enc)?);
        let top = l.len();
        // With `unroll` step s of the tile (0..depth) is read at its own offset, A's second half 32
        // bytes on with `shift_a`; without, a lap's step s at its offset from the lap's pointers.
        let a_shift = |s: u32| if cfg.unroll && cfg.shift_a && s >= x.d / 2 { 32 } else { 0 };
        let load_step = |l: &mut Vec<Inst>, s: u32| -> Result<(), Error> {
            for q in 0..x.rows / 4 {
                l.push(sm70bits::load_shared((areg + fs(s) * x.rows + 4 * q) as u8, Some(14), (4 * ra * s + a_shift(s) + 16 * q) as i32, 4).map_err(b)?);
            }
            for q in 0..x.cols / 4 {
                let piece = if cfg.split && x.cols == 8 { 4 * (x.bc / 2) * q } else { 16 * q };
                l.push(sm70bits::load_shared((breg + fs(s) * x.cols + 4 * q) as u8, Some(15), (4 * rb * s + piece) as i32, 4).map_err(b)?);
            }
            Ok(())
        };
        // A step's shared loads one by one (for `spread`).
        let lds_of = |s: u32| -> Result<Vec<Inst>, Error> {
            let mut v = Vec::new();
            load_step(&mut v, s)?;
            Ok(v)
        };
        let fire_step_with = |l: &mut Vec<Inst>, s: u32, mut loads: Vec<Inst>| -> Result<(), Error> {
            loads.reverse();
            for i in 0..x.rows {
                for c0 in 0..x.cols {
                    let cc = if cfg.ports && i % 2 == 1 { x.cols - 1 - c0 } else { c0 };
                    let r = accr(i, cc);
                    l.push(sm70fp::ffma(r, (areg + fs(s) * x.rows + i) as u8, (breg + fs(s) * x.cols + cc) as u8, r).map_err(f)?);
                }
                if let Some(ld) = loads.pop() {
                    l.push(ld);
                }
            }
            while let Some(ld) = loads.pop() {
                l.push(ld);
            }
            Ok(())
        };
        let fire_step = |l: &mut Vec<Inst>, s: u32| -> Result<(), Error> {
            for i in 0..x.rows {
                for c0 in 0..x.cols {
                    let cc = if cfg.ports && i % 2 == 1 { x.cols - 1 - c0 } else { c0 };
                    let r = accr(i, cc);
                    l.push(sm70fp::ffma(r, (areg + fs(s) * x.rows + i) as u8, (breg + fs(s) * x.cols + cc) as u8, r).map_err(f)?);
                }
            }
            Ok(())
        };
        stamp(l, 8);
        if cfg.unroll {
            load_step(l, 0)?;
            pre(l)?;
            for s in 0..x.d {
                if cfg.spread {
                    fire_step_with(l, s, if s + 1 < x.d { lds_of(s + 1)? } else { Vec::new() })?;
                    continue;
                }
                if s + 1 < x.d {
                    load_step(l, s + 1)?;
                }
                fire_step(l, s)?;
            }
            return Ok((l.len() - top) as u32);
        }
        if cfg.interleave {
            // Step 0's values; then for each step the next step's values asked, this step's multiply-adds fired.
            load_step(l, 0)?;
            end(l, 2)?;
            stamp(l, 12);
            for s in 0..x.g {
                if s + 1 < x.g {
                    load_step(l, s + 1)?;
                }
                fire_step(l, s)?;
            }
        } else {
            for s in 0..x.g {
                load_step(l, s)?;
            }
            end(l, 2)?;
            for s in 0..x.g {
                fire_step(l, s)?;
            }
        }
        end(l, 3)?;
        stamp(l, 16);
        bump(l, 12);
        l.push(sm70ops::iadd3_imm(14, 14, 4 * ra * x.g + if cfg.shift_a { 32 } else { 0 }).map_err(o)?);
        l.push(sm70ops::iadd3_imm(15, 15, 4 * rb * x.g).map_err(o)?);
        l.push(sm70ops::iadd3_imm(16, 16, 1).map_err(o)?);
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 16, x.d / x.g).map_err(o)?);
        l.push(sm70ops::bra(16 * (top as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
        Ok((l.len() - top) as u32)
    };
    let mut l: Vec<Inst> = Vec::new();
    let mut patches: Vec<(usize, usize, Option<(u8, bool)>)> = Vec::new();
    if timed {
        for s in 0..7 {
            l.push(sm70::mov_imm(stage(s), 0).map_err(enc)?);
        }
        crate::stagetime::start(&mut l, clock).map_err(|e| Error::Encode(alloc::format!("{e}")))?;
    }
    if let Some(at) = cfg.trace {
        // P3: this block stores its readings (block % TRACE_STRIDE == 0); the address of warp w of sampled block q.
        let words = 4 * x.tiles * (2 + 3 * (x.d / x.g) + 3);
        let (blocks, _) = grid(mx, cfg)?;
        let total = blocks[0].div_ceil(TRACE_STRIDE) as u64 * (x.t / 32) as u64 * words as u64;
        if at % 4 != 0 || (at & 0xFFFF_FFFF) + total > 1 << 32 {
            return Err(Error::Offset { what: "trace", offset: total });
        }
        l.push(sm70ops::s2r(t_now, sm70ops::SV_CTAID_X).map_err(o)?);
        l.push(sm70bits::lop_imm(t_tmp, t_now, TRACE_STRIDE - 1, Logic::And).map_err(b)?);
        l.push(sm70ops::isetp_imm(3, Cmp::Eq, false, t_tmp, 0).map_err(o)?);
        l.push(sm70bits::shr_imm(t_now, t_now, lg(TRACE_STRIDE), false).map_err(b)?);
        l.push(sm70ops::s2r(t_tmp, sm70ops::SV_TID_X).map_err(o)?);
        l.push(sm70bits::shr_imm(t_tmp, t_tmp, 5, false).map_err(b)?);
        l.push(sm70fp::imad_imm(t_now, t_now, x.t / 32, t_tmp).map_err(f)?);
        l.push(sm70::mov_imm(t_ptr, at as u32).map_err(enc)?);
        l.push(sm70fp::imad_imm(t_ptr, t_now, words, t_ptr).map_err(f)?);
        l.push(sm70::mov_imm(t_ptr + 1, (at >> 32) as u32).map_err(enc)?);
    }
    l.push(sm70ops::s2r(0, sm70ops::SV_TID_X).map_err(o)?);
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(o)?);
    if cfg.raster > 1 {
        let gm = cfg.raster;
        if !gm.is_power_of_two() || (m / x.br) % gm != 0 {
            return Err(Error::Shape { what: "m (block rows, for raster)", size: m / x.br, multiple: gm });
        }
        // Column R13 = (b >> lg G) & (nb - 1); row R19 = ((b >> lg(G nb)) << lg G) + (b & (G - 1)).
        l.push(sm70bits::shr_imm(13, 10, lg(gm), false).map_err(b)?);
        l.push(sm70bits::lop_imm(13, 13, x.nb - 1, Logic::And).map_err(b)?);
        l.push(sm70bits::shr_imm(19, 10, lg(gm * x.nb), false).map_err(b)?);
        l.push(sm70ops::shl_imm(19, 19, lg(gm)).map_err(o)?);
        l.push(sm70bits::lop_imm(22, 10, gm - 1, Logic::And).map_err(b)?);
        l.push(sm70ops::iadd3(19, 19, 22).map_err(o)?);
    } else {
        l.push(sm70bits::lop_imm(13, 10, x.nb - 1, Logic::And).map_err(b)?);
        l.push(sm70bits::shr_imm(19, 10, lg(x.nb), false).map_err(b)?);
    }
    l.push(sm70ops::shl_imm(11, 19, lg(x.br)).map_err(o)?);
    l.push(sm70ops::shl_imm(12, 13, lg(x.bc)).map_err(o)?);
    // The A pointer and where its chunks go (transposed, rows of ra words).
    l.push(sm70bits::lop_imm(13, 0, x.d4 - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 0, lg(x.d4), false).map_err(b)?);
    let k4 = k.wrapping_mul(4);
    l.push(sm70::mov_imm(4, a as u32).map_err(enc)?);
    l.push(sm70fp::imad_imm(4, 11, k4, 4).map_err(f)?);
    l.push(sm70fp::imad_imm(4, 19, k4, 4).map_err(f)?);
    l.push(sm70fp::imad_imm(4, 13, 16, 4).map_err(f)?);
    l.push(sm70::mov_imm(5, (a >> 32) as u32).map_err(enc)?);
    l.push(sm70::mov_imm(20, base0).map_err(enc)?);
    l.push(sm70fp::imad_imm(20, 13, 16 * ra, 20).map_err(f)?);
    l.push(sm70fp::imad_imm(20, 19, 4, 20).map_err(f)?);
    if cfg.shift_a {
        // k-quads 2 and 3 (the tile's second half) 32 bytes on.
        l.push(sm70bits::lop_imm(22, 13, 2, Logic::And).map_err(b)?);
        l.push(sm70fp::imad_imm(20, 22, 16, 20).map_err(f)?);
    }
    // The B pointer and where its chunks go (rows of rb words).
    l.push(sm70bits::lop_imm(13, 0, x.c4 - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 0, lg(x.c4), false).map_err(b)?);
    l.push(sm70::mov_imm(6, bm as u32).map_err(enc)?);
    l.push(sm70fp::imad_imm(6, 12, 4, 6).map_err(f)?);
    l.push(sm70fp::imad_imm(6, 13, 16, 6).map_err(f)?);
    l.push(sm70fp::imad_imm(6, 19, n.wrapping_mul(4), 6).map_err(f)?);
    l.push(sm70::mov_imm(7, (bm >> 32) as u32).map_err(enc)?);
    l.push(sm70::mov_imm(21, base0 + aoff).map_err(enc)?);
    l.push(sm70fp::imad_imm(21, 13, 16, 21).map_err(f)?);
    l.push(sm70fp::imad_imm(21, 19, 4 * rb, 21).map_err(f)?);
    // The thread's tile: its places in buffer 0 and its C address.
    l.push(sm70bits::lop_imm(13, 0, w0 - 1, Logic::And).map_err(b)?);
    l.push(sm70bits::shr_imm(19, 0, lg(w0), false).map_err(b)?);
    l.push(sm70::mov_imm(17, base0).map_err(enc)?);
    l.push(sm70fp::imad_imm(17, 19, 4 * x.rows, 17).map_err(f)?);
    l.push(sm70::mov_imm(18, base0 + aoff).map_err(enc)?);
    let split = cfg.split && x.cols == 8;
    // A thread's first column in the block: 4 wx with split columns, cols wx without.
    let col_step = if split { 16 } else { 4 * x.cols };
    l.push(sm70fp::imad_imm(18, 13, col_step, 18).map_err(f)?);
    l.push(sm70::mov_imm(8, c as u32).map_err(enc)?);
    l.push(sm70fp::imad_imm(8, 11, n.wrapping_mul(4), 8).map_err(f)?);
    l.push(sm70fp::imad_imm(8, 19, (4 * x.rows).wrapping_mul(n), 8).map_err(f)?);
    l.push(sm70fp::imad_imm(8, 12, 4, 8).map_err(f)?);
    l.push(sm70fp::imad_imm(8, 13, col_step, 8).map_err(f)?);
    l.push(sm70::mov_imm(9, (c >> 32) as u32).map_err(enc)?);
    for r in 0..x.rows * x.cols {
        l.push(sm70::mov_imm((acc0 + r) as u8, 0).map_err(enc)?);
    }
    l.push(sm70::mov_imm(1, 0).map_err(enc)?);
    end(&mut l, 0)?;
    { let s0 = l.len(); ask(&mut l, 0, true)?; ask_r.push((s0, l.len())); }
    if stages == 3 {
        { let s0 = l.len(); ask(&mut l, 1, true)?; ask_r.push((s0, l.len())); }
    }
    end(&mut l, 1)?;
    l.push(sm70ops::iadd3_imm(22, 20, 0).map_err(o)?);
    l.push(sm70ops::iadd3_imm(23, 21, 0).map_err(o)?);
    { let s0 = l.len(); put(&mut l, 0)?; put_r.push((s0, l.len())); }
    end(&mut l, 4)?;
    l.push(sm70sync::bar());
    end(&mut l, 5)?;
    let mut group_instructions = 0;
    if cfg.early && (!cfg.unroll || !cfg.ssb || stages != 2 || timed || tracing) {
        return Err(Error::Depth { depth: cfg.depth, group: cfg.group });
    }
    if stages == 2 && cfg.early {
        // The tile's step-0 shared loads first, then the global loads under @P2.
        let tile_top = l.len();
        l.push(sm70ops::iadd3_imm(13, 1, 1).map_err(o)?);
        l.push(sm70ops::isetp_imm(2, Cmp::Lt, false, 13, x.tiles).map_err(o)?);
        l.push(sm70bits::lop_imm(19, 1, 1, Logic::And).map_err(b)?);
        l.push(sm70fp::imad_imm(14, 19, buf, 17).map_err(f)?);
        l.push(sm70fp::imad_imm(15, 19, buf, 18).map_err(f)?);
        let mut asked: Vec<(usize, usize)> = Vec::new();
        {
            let s0 = l.len();
            let mut pre = |l: &mut Vec<Inst>| -> Result<(), Error> {
                let a0 = l.len();
                ask(l, 0, false)?;
                for inst in l[a0..].iter_mut() {
                    if inst[0] & 0xFFF == 0x981 {
                        inst[0] = inst[0] & !(0xF << 12) | 2 << 12;
                    }
                }
                asked.push((a0, l.len()));
                Ok(())
            };
            group_instructions = groups(&mut l, &mut pre)?;
            group_r.push((s0, l.len()));
        }
        ask_r.extend(asked);
        let skip_put = l.len();
        l.push(sm70::nop());
        l.push(sm70bits::lop_imm(19, 13, 1, Logic::And).map_err(b)?);
        l.push(sm70fp::imad_imm(22, 19, buf, 20).map_err(f)?);
        l.push(sm70fp::imad_imm(23, 19, buf, 21).map_err(f)?);
        moved.push(l.len());
        l.push(sm70ops::iadd3_imm(4, 4, 4 * x.d).map_err(o)?);
        moved.push(l.len());
        l.push(sm70ops::iadd3_imm(6, 6, (4 * x.d).wrapping_mul(n)).map_err(o)?);
        { let s0 = l.len(); put(&mut l, 0)?; put_r.push((s0, l.len())); }
        patches.push((skip_put, l.len(), Some((2, true))));
        l.push(sm70sync::bar());
        l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(o)?);
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, x.tiles).map_err(o)?);
        l.push(sm70ops::bra(16 * (tile_top as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    } else if stages == 2 {
        let tile_top = l.len();
        l.push(sm70ops::iadd3_imm(13, 1, 1).map_err(o)?);
        l.push(sm70ops::isetp_imm(2, Cmp::Lt, false, 13, x.tiles).map_err(o)?);
        stamp(&mut l, 0);
        let skip_ask = l.len();
        l.push(sm70::nop());
        { let s0 = l.len(); ask(&mut l, 0, !cfg.ssb)?; ask_r.push((s0, l.len())); }
        end(&mut l, 1)?;
        patches.push((skip_ask, l.len(), Some((2, true))));
        stamp(&mut l, 4);
        l.push(sm70bits::lop_imm(19, 1, 1, Logic::And).map_err(b)?);
        l.push(sm70fp::imad_imm(14, 19, buf, 17).map_err(f)?);
        l.push(sm70fp::imad_imm(15, 19, buf, 18).map_err(f)?);
        { let s0 = l.len(); group_instructions = groups(&mut l, &mut |_| Ok(()))?; group_r.push((s0, l.len())); }
        stamp(&mut l, 8);
        let skip_put = l.len();
        l.push(sm70::nop());
        l.push(sm70bits::lop_imm(19, 13, 1, Logic::And).map_err(b)?);
        l.push(sm70fp::imad_imm(22, 19, buf, 20).map_err(f)?);
        l.push(sm70fp::imad_imm(23, 19, buf, 21).map_err(f)?);
        if cfg.ssb {
            // The global loads' pointer steps, moved here from the ask.
            moved.push(l.len());
            l.push(sm70ops::iadd3_imm(4, 4, 4 * x.d).map_err(o)?);
            moved.push(l.len());
            l.push(sm70ops::iadd3_imm(6, 6, (4 * x.d).wrapping_mul(n)).map_err(o)?);
        }
        { let s0 = l.len(); put(&mut l, 0)?; put_r.push((s0, l.len())); }
        end(&mut l, 4)?;
        patches.push((skip_put, l.len(), Some((2, true))));
        stamp(&mut l, 12);
        l.push(sm70sync::bar());
        end(&mut l, 5)?;
        stamp(&mut l, 16);
        bump(&mut l, 20);
        l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(o)?);
        l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, x.tiles).map_err(o)?);
        l.push(sm70ops::bra(16 * (tile_top as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    } else {
        // R2: the current tile's buffer offset (kt mod 3), R3: the next one's ((kt + 1) mod 3).
        l.push(sm70::mov_imm(2, 0).map_err(enc)?);
        l.push(sm70::mov_imm(3, buf).map_err(enc)?);
        let top0 = l.len();
        let mut exit_at = 0;
        for p in 0..2u32 {
            // Tile kt + 2 into register set p, if it exists (P2).
            l.push(sm70ops::iadd3_imm(13, 1, 2).map_err(o)?);
            l.push(sm70ops::isetp_imm(2, Cmp::Lt, false, 13, x.tiles).map_err(o)?);
            let skip_ask = l.len();
            l.push(sm70::nop());
            { let s0 = l.len(); ask(&mut l, p, true)?; ask_r.push((s0, l.len())); }
            end(&mut l, 1)?;
            patches.push((skip_ask, l.len(), Some((2, true))));
            l.push(sm70ops::iadd3(14, 17, 2).map_err(o)?);
            l.push(sm70ops::iadd3(15, 18, 2).map_err(o)?);
            { let s0 = l.len(); group_instructions = groups(&mut l, &mut |_| Ok(()))?; group_r.push((s0, l.len())); }
            // Tile kt + 1 (register set 1 - p) into buffer (kt + 1) mod 3, if it exists (P4).
            l.push(sm70ops::iadd3_imm(13, 1, 1).map_err(o)?);
            l.push(sm70ops::isetp_imm(4, Cmp::Lt, false, 13, x.tiles).map_err(o)?);
            let skip_put = l.len();
            l.push(sm70::nop());
            l.push(sm70ops::iadd3(22, 20, 3).map_err(o)?);
            l.push(sm70ops::iadd3(23, 21, 3).map_err(o)?);
            { let s0 = l.len(); put(&mut l, 1 - p)?; put_r.push((s0, l.len())); }
            end(&mut l, 4)?;
            patches.push((skip_put, l.len(), Some((4, true))));
            l.push(sm70sync::bar());
            end(&mut l, 5)?;
            // The buffers move on: current = next, next = (next + buf) mod 3 buf.
            l.push(sm70ops::iadd3_imm(2, 3, 0).map_err(o)?);
            l.push(sm70ops::iadd3_imm(3, 3, buf).map_err(o)?);
            l.push(sm70ops::isetp_imm(5, Cmp::Ge, false, 3, 3 * buf).map_err(o)?);
            l.push(sm70ops::bra(16, Some((5, true))).map_err(o)?);
            l.push(sm70::mov_imm(3, 0).map_err(enc)?);
            l.push(sm70ops::iadd3_imm(1, 1, 1).map_err(o)?);
            l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 1, x.tiles).map_err(o)?);
            if p == 0 {
                exit_at = l.len();
                l.push(sm70::nop());
            } else {
                l.push(sm70ops::bra(16 * (top0 as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
            }
        }
        patches.push((exit_at, l.len(), Some((0, true))));
    }
    for i in 0..x.rows {
        for cc in 0..x.cols {
            l.push(sm70::nop());
            let col = if split { (cc % 4) + (cc / 4) * (x.bc / 2) } else { cc };
            l.push(sm70::store_global_32(8, accr(i, cc), (4 * (n * i + col)) as i32).map_err(enc)?);
        }
    }
    if let Some(stats) = cfg.timed {
        end(&mut l, 6)?;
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
        patches.push((skip, l.len(), Some((1, false))));
    }
    l.push(sm70::exit());
    for (at, target, pred) in patches {
        l[at] = sm70ops::bra(16 * (target as i32 - at as i32 - 1), pred).map_err(o)?;
    }
    crate::sm70timed::apply(&mut l).map_err(|e| Error::Encode(alloc::format!("scheduling: {e}")))?;
    let sched = |e: sm70sched::Error| Error::Encode(alloc::format!("{e}"));
    let is = |i: &Inst, op: u32| i[0] & 0xFFF == op;
    if cfg.pin {
        // The tile's global loads all on scoreboard 5; the first shared store of a put waits for it.
        for &(a, z) in &ask_r {
            for j in a..z {
                if is(&l[j], 0x981) {
                    let mut d = sm70sched::read(l[j][3]);
                    d.wr_bar = Some(5);
                    sm70sched::apply(&mut l[j], &d).map_err(sched)?;
                }
            }
        }
        for &(a, z) in &put_r {
            if let Some(j) = (a..z).find(|&j| is(&l[j], 0x988)) {
                let mut d = sm70sched::read(l[j][3]);
                d.wait_mask |= 1 << 5;
                sm70sched::apply(&mut l[j], &d).map_err(sched)?;
            }
        }
        // The groups: a step has rows / 4 + cols / 4 shared loads and rows * cols multiply-adds,
        // emitted in step order, so a load's and a multiply-add's step follow from their counts.
        // (Telling steps apart by runs is wrong: the last step's multiply-adds follow the step
        // before's with no load between them; the static check in tests/sim_sniper.rs found it.)
        let (lds_a_step, ffma_a_step) = (x.rows / 4 + x.cols / 4, x.rows * x.cols);
        for &(a, z) in &group_r {
            let (mut lds_n, mut ffma_n) = (0u32, 0u32);
            for j in a..z {
                let mut d = sm70sched::read(l[j][3]);
                if is(&l[j], 0x984) {
                    d.wr_bar = Some(((lds_n / lds_a_step) % 2) as u8);
                    d.rd_bar = None;
                    d.wait_mask = 0;
                    lds_n += 1;
                } else if is(&l[j], 0x223) {
                    d.wait_mask = if ffma_n % ffma_a_step == 0 { 1 << ((ffma_n / ffma_a_step) % 2) } else { 0 };
                    ffma_n += 1;
                } else {
                    let writes_ptr = matches!(l[j][0] >> 16 & 0xFF, 14 | 15) && is(&l[j], 0x810);
                    if is(&l[j], 0x947) {
                        d.wait_mask = 0;
                    } else if writes_ptr {
                        d.wait_mask = 0b11;
                    } else {
                        d.wait_mask &= 0b11;
                    }
                }
                sm70sched::apply(&mut l[j], &d).map_err(sched)?;
            }
        }
    }
    if cfg.free_ldg {
        if !cfg.pin {
            return Err(Error::Encode(alloc::format!("free_ldg needs pin")));
        }
        for &(a, z) in &ask_r {
            // Back from the ask: safe at an instruction that waits on scoreboard 5 or at the code's
            // start; not safe at one that counts on it (a read or a write barrier 5), except a
            // global load of another ask that writes none of this ask's registers.
            let dst = |i: &Inst| i[0] >> 16 & 0xFF;
            let mine: Vec<u32> = (a..z).filter(|&j| is(&l[j], 0x981)).map(|j| dst(&l[j])).collect();
            let mut safe = true;
            for j in (0..a).rev() {
                let d = sm70sched::read(l[j][3]);
                if d.wait_mask & 1 << 5 != 0 {
                    break;
                }
                let other_load = is(&l[j], 0x981) && !mine.iter().any(|&r| r.abs_diff(dst(&l[j])) < 4);
                if (d.wr_bar == Some(5) || d.rd_bar == Some(5)) && !other_load {
                    safe = false;
                    break;
                }
            }
            if !safe && !cfg.early {
                return Err(Error::Encode(alloc::format!("free_ldg: scoreboard 5 may be open before the ask at {a}")));
            }
            for j in a..z {
                if is(&l[j], 0x981) {
                    let mut d = sm70sched::read(l[j][3]);
                    d.wait_mask &= !(1 << 5);
                    sm70sched::apply(&mut l[j], &d).map_err(sched)?;
                }
            }
        }
    }
    if cfg.ports && !(cfg.reuse && cfg.banks) {
        return Err(Error::Encode(alloc::format!("ports needs reuse and banks")));
    }
    if cfg.ssb {
        for &(a, z) in &ask_r {
            let first = (a..z).find(|&j| is(&l[j], 0x981));
            for j in a..z {
                let mut d = sm70sched::read(l[j][3]);
                if is(&l[j], 0x981) {
                    d.rd_bar = Some(2);
                    d.wait_mask &= !0b11111;
                    if cfg.early && Some(j) == first {
                        d.wait_mask = 1 << 3;
                    }
                } else if is(&l[j], 0x810) {
                    d.wait_mask = 1 << 2;
                }
                sm70sched::apply(&mut l[j], &d).map_err(sched)?;
            }
        }
        for &j in &moved {
            let mut d = sm70sched::read(l[j][3]);
            d.wait_mask = 1 << 2;
            sm70sched::apply(&mut l[j], &d).map_err(sched)?;
        }
        for &(a, z) in &put_r {
            let first = (a..z).find(|&j| is(&l[j], 0x988));
            for j in a..z {
                if is(&l[j], 0x988) {
                    let mut d = sm70sched::read(l[j][3]);
                    d.rd_bar = Some(3);
                    d.wait_mask = if Some(j) == first { 1 << 5 } else { 0 };
                    sm70sched::apply(&mut l[j], &d).map_err(sched)?;
                }
            }
        }
    }
    if cfg.stay || cfg.stay_all {
        for &(a, z) in &group_r {
            for j in a..z {
                let variable = is(&l[j], 0x984) || is(&l[j], 0x981) || is(&l[j], 0x988) || is(&l[j], 0xB1D);
                let long = sm70sched::read(l[j][3]).delay > 2 && !variable;
                if (cfg.stay_all && !long) || is(&l[j], 0x223) {
                    let mut d = sm70sched::read(l[j][3]);
                    d.yld = true;
                    sm70sched::apply(&mut l[j], &d).map_err(sched)?;
                }
            }
        }
    }
    if cfg.reuse {
        // Reuse flag for the first source of a multiply-add whose next instruction is a multiply-add with the same first source.
        for &(a, z) in &group_r {
            for j in a..z.saturating_sub(1) {
                if is(&l[j], 0x223) && is(&l[j + 1], 0x223) && (l[j][0] >> 24 & 0xFF) == (l[j + 1][0] >> 24 & 0xFF) {
                    let mut d = sm70sched::read(l[j][3]);
                    d.reuse_mask |= 1;
                    sm70sched::apply(&mut l[j], &d).map_err(sched)?;
                }
                // Slot 1 (b) too, with the swirl.
                if cfg.ports && is(&l[j], 0x223) && is(&l[j + 1], 0x223) && (l[j][1] & 0xFF) == (l[j + 1][1] & 0xFF) {
                    let mut d = sm70sched::read(l[j][3]);
                    d.reuse_mask |= 2;
                    sm70sched::apply(&mut l[j], &d).map_err(sched)?;
                }
            }
        }
    }
    if cfg.weak {
        for inst in l.iter_mut() {
            if is(inst, 0x981) || is(inst, 0x986) {
                inst[2] &= !(7 << 13);
            }
        }
    }
    sm70sync::finish(&mut l).map_err(|e| Error::Encode(alloc::format!("the barrier's scheduling: {e}")))?;
    // The trace written into its placeholders, with its own scheduling words; each keeps at least
    // the delay and the waits the scheduler gave the placeholder.
    for &(at, kind, val) in trace_at.borrow().iter() {
        let keep = |l: &Vec<Inst>, j: usize| sm70sched::read(l[j][3]);
        if kind == 0 {
            let (d0, d1, d2) = (keep(&l, at), keep(&l, at + 1), keep(&l, at + 2));
            // The reading waits for the last store's read of the reading register; 4 cycles, then
            // the NOP's 1, before the store reads it (CS2R scheduled as a fixed-latency ALU
            // write: 5 cycles to a store).
            let mut c = crate::stagetime::clock(t_now);
            sm70sched::apply(&mut c, &sm70sched::Deps { delay: d0.delay.max(4), yld: d0.yld, wr_bar: None, rd_bar: None, wait_mask: d0.wait_mask | 1 << 4, reuse_mask: 0 }).map_err(sched)?;
            l[at] = c;
            let mut nop = sm70::nop();
            sm70sched::apply(&mut nop, &sm70sched::Deps { delay: d1.delay.max(1), yld: d1.yld, wr_bar: None, rd_bar: None, wait_mask: d1.wait_mask, reuse_mask: 0 }).map_err(sched)?;
            l[at + 1] = nop;
            // The store, only in the sampled blocks (P3).
            let mut st = sm70::store_global_32(t_ptr, t_now, val).map_err(enc)?;
            st[0] = st[0] & !(0xF << 12) | 3 << 12;
            sm70sched::apply(&mut st, &sm70sched::Deps { delay: d2.delay.max(1), yld: d2.yld, wr_bar: None, rd_bar: Some(4), wait_mask: d2.wait_mask, reuse_mask: 0 }).map_err(sched)?;
            l[at + 2] = st;
        } else {
            let d0 = keep(&l, at);
            let mut bp = sm70ops::iadd3_imm(t_ptr, t_ptr, val as u32).map_err(o)?;
            sm70sched::apply(&mut bp, &sm70sched::Deps { delay: d0.delay.max(1), yld: d0.yld, wr_bar: None, rd_bar: None, wait_mask: d0.wait_mask | 1 << 4, reuse_mask: 0 }).map_err(sched)?;
            l[at] = bp;
        }
    }
    Ok(Built {
        words: l.concat(),
        registers: (highest + 1 + sm70::RESERVED_GPRS).max(cfg.registers_floor),
        shared_bytes: shared as u32,
        barriers: 1,
        group_instructions,
        group_multiply_adds: x.rows * x.cols * x.g,
    })
}
