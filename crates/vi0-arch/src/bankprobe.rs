//! BANK PROBE (2026-11-30, third round fix 3, know-your-guess rule 4: the smallest test): which
//! FFMA operand pattern makes the card's dispatch stall. The champion 20976 spends 6.24 % of its
//! stall samples on dispatch, spread over its FFMAs; cutting the FFMAs whose register-file reads
//! share a bank by reg % 2 from 86 to 22 (knob 512) moved dispatch only 0.149 -> 0.142, so the
//! bank rule we assumed (Jia et al. for Volta / Turing: reg % 2) is not known to be Ada's.
//!
//! The kernel is the champion FMA loop's layout (fmaloop: 512 x 512 blocks of 16 x 16 threads,
//! registers only, a counter, a compare and a branch a round, one word stored a thread), with a
//! round of 64 FFMAs on 16 chains whose registers are chosen by `Pattern`: the a register and
//! whether it is kept by the reuse flag, and the banks (reg % 4) of a, b and c. Every value is 1.0
//! (a = b = 1, c counts up), so each chain ends at 4 * rounds exactly and the stored word (chain
//! 0) is known before the run. ncu's dispatch stall and cycles per FFMA then tell the rule.
//!
//! CAVEAT (2026-11-30, found after both probe rounds): these probes' FFMAs carry the scheduling
//! word sm70timed gives (delay 1, stay bit 109 = 0), while ptxas 12.4 and the champion set the
//! stay bit on every FFMA (stall 1, yield-bit 1; tests/ccshape_ctrl.rs). The probes reached only
//! about 50 % issue with 2 warps a scheduler; the champion 88.7 %. Every probe result holds for
//! these probes; carrying it to the champion is UNVERIFIED until the probes are rerun with the
//! stay bit (the b / c parity rule, "consecutive banks cost nothing", "loop size up to 64 KB").

use alloc::{format, vec::Vec};

use crate::sm70::{self, Inst};
use crate::sm70fp;
use crate::sm70ops::{self, Cmp};

/// One probe's register pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pattern {
    /// a's register bank (reg % 4).
    pub a_bank: u8,
    /// b's register bank.
    pub b_bank: u8,
    /// c's (the chains') register bank.
    pub c_bank: u8,
    /// true: one a register, kept by the reuse flag; false: two a registers (banks a_bank and
    /// a_bank + 4 apart, the same bank) taken in turn, no reuse.
    pub reuse_a: bool,
    /// ALTERNATION (2026-11-30, round 2): on odd instructions b's bank is b_bank ^ alt, and odd
    /// chains' c bank is c_bank ^ alt (a chain is always written by instructions of one parity),
    /// so consecutive FFMAs read b and c from other banks. 0: none. MEASURED 2026-11-30
    /// (probe-20261130-172308): 6 and 7 the same as 0 (dispatch 0.705, 51.9 % issue): consecutive
    /// FFMAs on one bank cost nothing; that hypothesis is DISPROVEN.
    pub alt: u8,
}

/// The probes, by number (`vi0os cubin champion --bankprobe N`).
pub const PATTERNS: [Pattern; 8] = [
    Pattern { a_bank: 2, b_bank: 0, c_bank: 1, reuse_a: true, alt: 0 },  // 0: a kept; b, c differ by % 2 and % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 2, reuse_a: true, alt: 0 },  // 1: a kept; b, c the same % 2, not % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 0, reuse_a: true, alt: 0 },  // 2: a kept; b, c the same % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 1, reuse_a: false, alt: 0 }, // 3: no reuse; a, b, c all differ % 4
    Pattern { a_bank: 0, b_bank: 0, c_bank: 0, reuse_a: false, alt: 0 }, // 4: no reuse; a, b, c the same % 4
    Pattern { a_bank: 1, b_bank: 3, c_bank: 1, reuse_a: false, alt: 0 }, // 5: no reuse; a, b, c the same % 2, a = c % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 1, reuse_a: true, alt: 1 },  // 6: as 0, but consecutive FFMAs swap b's and c's % 2 banks
    Pattern { a_bank: 2, b_bank: 0, c_bank: 1, reuse_a: true, alt: 2 },  // 7: as 0, consecutive FFMAs other % 4 banks, the same % 2
];

const CHAINS: u32 = 16;
const PER_ROUND: u32 = 64;
const B_REGS: u32 = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub alloc::string::String);

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "bankprobe: {}", self.0)
    }
}

pub struct Built {
    pub words: Vec<u32>,
    pub registers: u32,
}

fn a_reg(p: &Pattern, i: u32) -> u8 { if p.reuse_a || i % 2 == 0 { 16 + p.a_bank } else { 20 + p.a_bank } }
fn b_reg(p: &Pattern, k: u32, i: u32) -> u8 { (32 + 4 * k + (p.b_bank ^ if i % 2 == 1 { p.alt } else { 0 }) as u32) as u8 }
fn c_reg(p: &Pattern, j: u32) -> u8 { (64 + 4 * j + (p.c_bank ^ if j % 2 == 1 { p.alt } else { 0 }) as u32) as u8 }

/// The word every thread stores: chain 0 after `rounds` rounds (4 FFMAs of 1 * 1 + c a round).
pub fn expected(rounds: u32) -> u32 {
    (4.0f32 * rounds as f32).to_bits()
}

/// The stored word of `build_len`: chain 0 gets rounds * per_round / 16 FFMAs of 1 * 1.
pub fn expected_len(rounds: u32, per_round: u32) -> u32 {
    ((rounds * per_round / CHAINS) as f32).to_bits()
}

/// The probe kernel: thread i stores chain 0 at out + 4 i; blocks [512, 512] of [16, 16].
pub fn build(p: &Pattern, out: u64, rounds: u32) -> Result<Built, Error> {
    build_len(p, out, rounds, PER_ROUND)
}

/// LOOP-SIZE PROBE (2026-11-30, round 2 fix 3): `per_round` FFMAs a round (a multiple of 16),
/// so the loop is about 16 * per_round bytes; `rounds * per_round / 16` FFMAs a chain. The
/// champion's no_instruction stall (3.0 % of its samples; CORRECTED 2026-11-30: not at the loop's
/// top but on the first instruction of every 128-byte line, see docs/NSIGHT.md) against the loop's
/// size. MEASURED 2026-11-30 (probe-20261130-172308): no_instruction <= 0.03 for loops of 1 to
/// ~64 KB; the loop's size is DISPROVEN as the champion's no_instruction cause.
pub fn build_len(p: &Pattern, out: u64, rounds: u32, per_round: u32) -> Result<Built, Error> {
    build_opts(p, out, rounds, per_round, false)
}

/// STAY (2026-11-30, the probes' fix): `stay` sets bit 109 on the loop's instructions as
/// ccshape does (fixed latency with a delay of 2 or less, and the variable ones), as ptxas 12.4
/// sets it on every FFMA (stall 1, yield-bit 1). Without it (the first two probe rounds) the
/// probes reached about 50 % issue; the champion, with it, 88.7 %.
pub fn build_opts(p: &Pattern, out: u64, rounds: u32, per_round: u32, stay: bool) -> Result<Built, Error> {
    build_block(p, out, rounds, per_round, stay, 256)
}

/// ONE WARP A SCHEDULER (2026-11-30, the second research agent's idea 3): `threads` = 128 (blocks
/// of 16 x 8 in a grid of 512 x 1024, the same 8192 x 8192 threads); with all the dynamic shared
/// memory a block can ask for (vi0os --probe-warps1) one block, 4 warps, sits on an SM, one warp
/// a scheduler. Against the 2-warp probe: if issue rises above 8 / 9, the cost is the switch
/// between warps (Jia et al.: one cycle); if slot-0 no_instruction grows, it is the fetch.
pub fn build_block(p: &Pattern, out: u64, rounds: u32, per_round: u32, stay: bool, threads: u32) -> Result<Built, Error> {
    build_full(p, out, rounds, per_round, stay, threads, false)
}

/// DATA (2026-11-30, the clock question): with `data`, a holds DATA_A and the 8 b registers hold
/// DATA_B (values like the matmul's, in -2 .. 2) instead of 1.0, so the multipliers' bits toggle
/// as in a real product. The same FFMAs, the same registers: the power and clock difference is
/// the data's. The stored word is chain 0's sum in the kernel's own FFMA order (`expected_data`).
pub const DATA_A: f32 = 0.734_375;
pub const DATA_B: [f32; 8] = [1.913_7, -0.482_3, 1.071_9, -1.766_2, 0.290_8, -1.155_4, 1.648_1, -0.877_6];

/// Chain 0's word of `build_full(.., data = true)`: chain 0 is updated by FFMAs i = 16 m of
/// every round, with b index (i + i / 16) % 8, a * b + c each, in that order.
pub fn expected_data(rounds: u32, per_round: u32, fma: &dyn Fn(f32, f32, f32) -> f32) -> u32 {
    let mut c = 0f32;
    for _ in 0..rounds {
        for i in (0..per_round).step_by(CHAINS as usize) {
            let k = ((i + i / CHAINS) % B_REGS) as usize;
            c = fma(DATA_A, DATA_B[k], c);
        }
    }
    c.to_bits()
}

pub fn build_full(p: &Pattern, out: u64, rounds: u32, per_round: u32, stay: bool, threads: u32, data: bool) -> Result<Built, Error> {
    if threads != 256 && threads != 128 {
        return Err(Error(format!("threads {threads}: 256 or 128")));
    }
    if per_round % CHAINS != 0 || per_round == 0 {
        return Err(Error(format!("per_round {per_round}: a multiple of {CHAINS}")));
    }
    let e = |x: &dyn core::fmt::Display| Error(format!("{x}"));
    let mut l: Vec<Inst> = Vec::new();
    // R10 = 4 * (the thread's index), as fmaloop.
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 11, 512, 10).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(11, 13, 16, 11).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 10, threads, 11).map_err(|x| e(&x))?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(0, 0).map_err(|x| e(&x))?);
    let one = 1.0f32.to_bits();
    for r in [a_reg(p, 0), a_reg(p, 1)] {
        l.push(sm70::mov_imm(r, if data { DATA_A.to_bits() } else { one }).map_err(|x| e(&x))?);
    }
    for k in 0..B_REGS {
        for i in 0..2 {
            l.push(sm70::mov_imm(b_reg(p, k, i), if data { DATA_B[k as usize].to_bits() } else { one }).map_err(|x| e(&x))?);
        }
    }
    for j in 0..CHAINS {
        l.push(sm70::mov_imm(c_reg(p, j), 0).map_err(|x| e(&x))?);
    }
    let top = l.len();
    let mut ffmas = Vec::new();
    for i in 0..per_round {
        let j = i % CHAINS;
        let k = (i + i / CHAINS) % B_REGS;
        ffmas.push(l.len());
        l.push(sm70fp::ffma(c_reg(p, j), a_reg(p, i), b_reg(p, k, i), c_reg(p, j)).map_err(|x| e(&x))?);
    }
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(|x| e(&x))?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, rounds).map_err(|x| e(&x))?);
    let back = -16 * (l.len() as i32 + 1 - top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(2, out as u32).map_err(|x| e(&x))?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(3, (out >> 32) as u32).map_err(|x| e(&x))?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, c_reg(p, 0), 0).map_err(|x| e(&x))?);
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|x| e(&x))?;
    if stay {
        let back = ffmas[ffmas.len() - 1] + 3;
        for j in top..=back {
            let mut d = crate::sm70sched::read(l[j][3]);
            if d.delay <= 2 || d.wr_bar.is_some() {
                d.yld = true;
                crate::sm70sched::apply(&mut l[j], &d).map_err(|x| e(&x))?;
            }
        }
    }
    if p.reuse_a {
        for w in ffmas.windows(2) {
            let mut d = crate::sm70sched::read(l[w[0]][3]);
            d.reuse_mask |= 1;
            crate::sm70sched::apply(&mut l[w[0]], &d).map_err(|x| e(&x))?;
        }
    }
    let highest = 64 + 4 * (CHAINS - 1) + 3;
    Ok(Built { words: l.iter().flat_map(|i| i.iter().copied()).collect(), registers: highest + 1 + sm70::RESERVED_GPRS })
}

/// REPLAY PROBE (2026-11-30, improvement 2): the champion's own FFMA stream without its memory
/// instructions. The first two steps of a tile of ccshape's `Shape { knob, ..BANANADIAL }` (256
/// FFMAs, the champion's registers, delays, stay bits and reuse flags; wait masks cleared, as
/// nothing is loaded) in a loop of `rounds`, in the probes' layout. Its dispatch stall against
/// the champion's (0.149) tells whether the FFMA pattern itself or its meeting with the loads,
/// copies and barriers makes it. Every a / b register holds 1.0 and every accumulator starts at 0,
/// so the stored accumulator ends at 2 * rounds.
pub fn build_replay(out: u64, rounds: u32, knob: u32) -> Result<Built, Error> {
    build_replay_mode(out, rounds, knob, 0)
}

/// REPLAY VARIANTS (2026-11-30): one change each to the champion's FFMA words, to find which part
/// of its pattern costs the dispatch stall the replay showed (0.075 against <= 0.03 in the pure
/// probes). `mode` 0: as the champion; 1: no reuse flags; 2: only a's reuse (bit 0); 3: only b's
/// reuse (bit 1). Then (2026-11-30, measured: modes 1 / 2 / 3 issue 49.7 / 87.6 / 51.0 % against
/// mode 0's 91.0 %; 86 of the champion's 2048 FFMAs read a, b and c all from the register file,
/// 64 of them the FFMA right after an interleaved LDS): 4: the FFMAs of knob + 512 (reuse kept
/// across the loads), still no loads; 5: the champion's FFMAs WITH a load at each place the
/// champion has one (LDS.32 of shared word 0 into R14, never read: the result does not change);
/// 6: as 5 with knob + 512's FFMAs (does the card keep a reuse across an LDS?).
pub fn build_replay_mode(out: u64, rounds: u32, knob: u32, mode: u32) -> Result<Built, Error> {
    if mode > 10 {
        return Err(Error(format!("replay mode {mode}: 0..10")));
    }
    // Mode 10 (2026-11-30): the champion's whole loop of FFMAs (all 16 steps, 2048), its own words,
    // no loads. The champion's report puts 2.5 % of all samples as dispatch on the FFMA at slot 0
    // of a 128-byte line (the probe 0.15 %); the 256-FFMA replay had its dispatch on slots 1, 2, 6,
    // 7. Whether the slot-0 cost comes with the FFMA stream at its full length or with the loads.
    // Run with rounds / 8 for the same FFMA count (each accumulator gets 16 a round, not 2).
    let nff: usize = if mode == 10 { 2048 } else { 256 };
    let knob = if mode == 4 || mode == 6 { knob | 512 } else { knob };
    let with_lds = (5..=9).contains(&mode);
    // Mode 7 (2026-11-30, measured: modes 5 = 6 = 93.2 %, dispatch 0.019, so the broken reuse next
    // to an LDS costs nothing): the champion's FFMAs with loads of the champion's own widths
    // (LDS.128 / LDS.64 / LDS.32, as its loads are) into unread registers. Does writing 2 or 4
    // registers a load bring the champion's dispatch stall (0.149)?
    let wide = (7..=9).contains(&mode);
    // Modes 8 / 9 (2026-11-30; mode 7 measured 85.5 % issue, dispatch 0.174 against mode 5's
    // 93.2 % / 0.019): the same bytes as 7 in other widths at the same places. 8: every 128-bit
    // load as two 64-bit ones (24 loads per 256 FFMAs); 9: every pair of 64-bit loads as one
    // 128-bit load (12 loads). Whether the cost follows the loads' count or their width.
    use crate::ccshape::{self, Shape};
    let e = |x: &dyn core::fmt::Display| Error(format!("{x}"));
    let mx = crate::fpkernels::Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let sh = Shape { knob, ..Shape::BANANADIAL };
    let champ = ccshape::build(&mx, &sh).map_err(|x| e(&x))?;
    let cw = &champ.words;
    let ff: Vec<Inst> = (0..cw.len() / 4).filter(|&i| cw[4 * i] & 0xFFF == 0x223).map(|i| [cw[4 * i], cw[4 * i + 1], cw[4 * i + 2], cw[4 * i + 3]]).take(nff).collect();
    // For modes 5 / 6: after which of the 256 FFMAs the champion has its shared loads (counts).
    let mut lds_after = alloc::vec![0u32; nff];
    let mut widths: Vec<u32> = Vec::new();
    {
        let mut seen = 0usize;
        for i in 0..cw.len() / 4 {
            let op = cw[4 * i] & 0xFFF;
            if op == 0x223 {
                seen += 1;
                if seen > nff { break; }
            } else if op == 0x984 && seen > 0 && seen <= nff && cw[4 * i] >> 24 & 0xFF != 0xFF {
                lds_after[seen - 1] += 1;
                widths.push(match cw[4 * i + 2] >> 9 & 7 { 6 => 4, 5 => 2, _ => 1 });
            }
        }
    }
    if ff.len() != nff {
        return Err(Error(format!("the champion has {} FFMAs, not {nff}", ff.len())));
    }
    let dsts: alloc::collections::BTreeSet<u8> = ff.iter().map(|w| (w[0] >> 16 & 0xFF) as u8).collect();
    let srcs: alloc::collections::BTreeSet<u8> = ff.iter().flat_map(|w| [(w[0] >> 24 & 0xFF) as u8, (w[1] & 0xFF) as u8]).filter(|r| !dsts.contains(r)).collect();
    if srcs.iter().chain(dsts.iter()).any(|&r| r < 24) {
        return Err(Error("a champion FFMA register below R24 (the probe's own registers)".into()));
    }
    let mut l: Vec<Inst> = Vec::new();
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 11, 512, 10).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(11, 13, 16, 11).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 10, 256, 11).map_err(|x| e(&x))?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(0, 0).map_err(|x| e(&x))?);
    for &r in &srcs {
        l.push(sm70::mov_imm(r, 1.0f32.to_bits()).map_err(|x| e(&x))?);
    }
    for &r in &dsts {
        l.push(sm70::mov_imm(r, 0).map_err(|x| e(&x))?);
    }
    let top = l.len();
    // (2026-11-30) The loads write 8 registers in turn, never read, and wait for nothing: the
    // first version wrote R14 only, so each load waited for the one before (short_scoreboard
    // 0.762, modes 5 = 6 = 72.9 %, occ probe-20261130-191611): not a test of the reuse.
    const SINK: [u8; 8] = [4, 5, 6, 7, 8, 9, 12, 14];
    let mut at: Vec<usize> = Vec::new();
    let mut loads: Vec<usize> = Vec::new();
    // n: the champion's load this is (its width in `widths`); a64: 64-bit loads seen (mode 9 pairs).
    let (mut n, mut a64) = (0usize, 0usize);
    for (x, w) in ff.iter().enumerate() {
        at.push(l.len());
        l.push(*w);
        if with_lds {
            for _ in 0..lds_after[x] {
                if wide {
                    // Quads R4..R7, R16..R19, R20..R23 in turn (a 128-bit load needs a multiple of 4).
                    let words = widths.get(n).copied().unwrap_or(1);
                    let dst = [4u8, 16, 20][n % 3];
                    let pieces: Vec<u32> = match (mode, words) {
                        (8, 4) => alloc::vec![2, 2],
                        (9, 2) => { a64 += 1; if a64 % 2 == 1 { alloc::vec![4] } else { alloc::vec![] } }
                        _ => alloc::vec![words],
                    };
                    for (pi, wd) in pieces.into_iter().enumerate() {
                        loads.push(l.len());
                        l.push(crate::sm70bits::load_shared(dst + 2 * pi as u8, None, 0, wd as u8).map_err(|x| e(&x))?);
                    }
                } else {
                    loads.push(l.len());
                    l.push(crate::sm70bits::load_shared_32(SINK[n % SINK.len()], None, 0).map_err(|x| e(&x))?);
                }
                n += 1;
            }
        }
    }
    let after = l.len();
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(|x| e(&x))?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, rounds).map_err(|x| e(&x))?);
    let back = -16 * (l.len() as i32 + 1 - top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(|x| e(&x))?);
    let keep = (ff[0][0] >> 16 & 0xFF) as u8;
    l.push(sm70::mov_imm(2, out as u32).map_err(|x| e(&x))?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(3, (out >> 32) as u32).map_err(|x| e(&x))?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, keep, 0).map_err(|x| e(&x))?);
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|x| e(&x))?;
    // The champion's own scheduling words on its FFMAs, without waits (nothing is loaded) and
    // without the last one's reuse (the next instruction is the counter, not an FFMA).
    for (x, w) in ff.iter().enumerate() {
        let mut d = crate::sm70sched::read(w[3]);
        d.wait_mask = 0;
        d.rd_bar = None;
        d.wr_bar = None;
        if x == ff.len() - 1 {
            d.reuse_mask = 0;
        }
        d.reuse_mask &= match mode { 1 => 0, 2 => 1, 3 => 2, _ => 3 };
        let mut inst = l[at[x]];
        crate::sm70sched::apply(&mut inst, &d).map_err(|x| e(&x))?;
        l[at[x]] = inst;
    }
    let _ = after;
    for &j in &loads {
        let mut d = crate::sm70sched::read(l[j][3]);
        d.wait_mask = 0;
        d.wr_bar = None;
        d.rd_bar = None;
        let mut inst = l[j];
        crate::sm70sched::apply(&mut inst, &d).map_err(|x| e(&x))?;
        l[j] = inst;
    }
    Ok(Built { words: l.iter().flat_map(|i| i.iter().copied()).collect(), registers: champ.registers })
}

/// The word every replay thread stores: two steps a round add 1 * 1 twice to each accumulator.
pub fn expected_replay(rounds: u32) -> u32 {
    (2.0f32 * rounds as f32).to_bits()
}

/// WIDE PROBE (2026-11-30): the long loop (`build_full`, pattern 0's a, stay bit) with the
/// champion's accumulator count: 128 accumulators R120..R247 (the champion's place, in its
/// `c ^ 1` order) instead of 16 chains, each updated per_round / 128 times a round, b in R32..R47
/// with b's % 2 bank never c's (the b / c parity rule kept). The champion's FFMA stream (replay
/// 10) puts its dispatch stall on slot 0 of each 128-byte line and has no_instruction 0.144; the
/// long loop (16 chains) neither. Whether the accumulators' number makes it.
pub fn build_wide(out: u64, rounds: u32, per_round: u32, stay: bool) -> Result<Built, Error> {
    const ACCS: u32 = 128;
    if per_round % ACCS != 0 || per_round == 0 {
        return Err(Error(format!("per_round {per_round}: a multiple of {ACCS}")));
    }
    let e = |x: &dyn core::fmt::Display| Error(format!("{x}"));
    let acc = |j: u32| (120 + (j ^ 1)) as u8;
    let b = |i: u32| (32 + 2 * ((i / 2) % 8) + i % 2) as u8;
    let a: u8 = 18;
    let mut l: Vec<Inst> = Vec::new();
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 11, 512, 10).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(11, 13, 16, 11).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 10, 256, 11).map_err(|x| e(&x))?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(0, 0).map_err(|x| e(&x))?);
    let one = 1.0f32.to_bits();
    l.push(sm70::mov_imm(a, one).map_err(|x| e(&x))?);
    for i in 0..16 {
        l.push(sm70::mov_imm(b(i), one).map_err(|x| e(&x))?);
    }
    for j in 0..ACCS {
        l.push(sm70::mov_imm(acc(j), 0).map_err(|x| e(&x))?);
    }
    let top = l.len();
    let mut ffmas = Vec::new();
    for i in 0..per_round {
        let j = i % ACCS;
        ffmas.push(l.len());
        // b's index follows the accumulator's parity: acc(j) % 2 = 1 - j % 2, b(i) % 2 = i % 2 = j % 2.
        l.push(sm70fp::ffma(acc(j), a, b(i), acc(j)).map_err(|x| e(&x))?);
    }
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(|x| e(&x))?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, rounds).map_err(|x| e(&x))?);
    let back = -16 * (l.len() as i32 + 1 - top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(2, out as u32).map_err(|x| e(&x))?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(3, (out >> 32) as u32).map_err(|x| e(&x))?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, acc(0), 0).map_err(|x| e(&x))?);
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|x| e(&x))?;
    if stay {
        let back = ffmas[ffmas.len() - 1] + 3;
        for j in top..=back {
            let mut d = crate::sm70sched::read(l[j][3]);
            if d.delay <= 2 || d.wr_bar.is_some() {
                d.yld = true;
                crate::sm70sched::apply(&mut l[j], &d).map_err(|x| e(&x))?;
            }
        }
    }
    for w in ffmas.windows(2) {
        let mut d = crate::sm70sched::read(l[w[0]][3]);
        d.reuse_mask |= 1;
        crate::sm70sched::apply(&mut l[w[0]], &d).map_err(|x| e(&x))?;
    }
    Ok(Built { words: l.iter().flat_map(|i| i.iter().copied()).collect(), registers: 248 + sm70::RESERVED_GPRS })
}

/// The stored word of `build_wide`: accumulator 0 gets rounds * per_round / 128 FFMAs of 1 * 1.
pub fn expected_wide(rounds: u32, per_round: u32) -> u32 {
    ((rounds * per_round / 128) as f32).to_bits()
}

/// ROWS PROBE (2026-11-30): the wide probe with the champion's row structure: a changes every 16
/// FFMAs (8 rows, a in R16 + row), 16 b registers (R32 + column) in a snake order (even rows column
/// 0..15, odd rows 15..0) so a row change keeps b (b's reuse) and reads only the new a and the
/// accumulator, in different % 2 banks (a % 2 = row % 2; the row's first accumulator R120 +
/// (j ^ 1) has the other parity). Reuse flags wherever the next FFMA has the same a or b. One
/// change against `build_wide`: whether a changing every 16 FFMAs makes the champion's slot-0 cost.
pub fn build_rows(out: u64, rounds: u32, per_round: u32, stay: bool) -> Result<Built, Error> {
    const ACCS: u32 = 128;
    if per_round % ACCS != 0 || per_round == 0 {
        return Err(Error(format!("per_round {per_round}: a multiple of {ACCS}")));
    }
    let e = |x: &dyn core::fmt::Display| Error(format!("{x}"));
    let acc = |j: u32| (120 + (j ^ 1)) as u8;
    let place = |i: u32| { let row = (i / 16) % 8; let k = i % 16; (row, if row % 2 == 0 { k } else { 15 - k }) };
    let mut l: Vec<Inst> = Vec::new();
    l.push(sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70fp::SV_CTAID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 11, 512, 10).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(|x| e(&x))?);
    l.push(sm70ops::s2r(13, sm70fp::SV_TID_Y).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(11, 13, 16, 11).map_err(|x| e(&x))?);
    l.push(sm70fp::imad_imm(10, 10, 256, 11).map_err(|x| e(&x))?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(0, 0).map_err(|x| e(&x))?);
    let one = 1.0f32.to_bits();
    for r in 0..8u8 {
        l.push(sm70::mov_imm(16 + r, one).map_err(|x| e(&x))?);
    }
    for c in 0..16u8 {
        l.push(sm70::mov_imm(32 + c, one).map_err(|x| e(&x))?);
    }
    for j in 0..ACCS {
        l.push(sm70::mov_imm(acc(j), 0).map_err(|x| e(&x))?);
    }
    let top = l.len();
    let mut ffmas = Vec::new();
    let mut regs = Vec::new();
    for i in 0..per_round {
        let (row, col) = place(i);
        let (a, b, c) = ((16 + row) as u8, (32 + col) as u8, acc(16 * row + col));
        ffmas.push(l.len());
        regs.push((a, b));
        l.push(sm70fp::ffma(c, a, b, c).map_err(|x| e(&x))?);
    }
    l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(|x| e(&x))?);
    l.push(sm70ops::isetp_imm(0, Cmp::Lt, false, 0, rounds).map_err(|x| e(&x))?);
    let back = -16 * (l.len() as i32 + 1 - top as i32);
    l.push(sm70ops::bra(back, Some((0, false))).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(2, out as u32).map_err(|x| e(&x))?);
    l.push(sm70ops::iadd3(2, 2, 10).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(3, (out >> 32) as u32).map_err(|x| e(&x))?);
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, acc(0), 0).map_err(|x| e(&x))?);
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|x| e(&x))?;
    if stay {
        let back = ffmas[ffmas.len() - 1] + 3;
        for j in top..=back {
            let mut d = crate::sm70sched::read(l[j][3]);
            if d.delay <= 2 || d.wr_bar.is_some() {
                d.yld = true;
                crate::sm70sched::apply(&mut l[j], &d).map_err(|x| e(&x))?;
            }
        }
    }
    for x in 0..ffmas.len() - 1 {
        let mut d = crate::sm70sched::read(l[ffmas[x]][3]);
        d.reuse_mask |= (regs[x].0 == regs[x + 1].0) as u8 | ((regs[x].1 == regs[x + 1].1) as u8) << 1;
        crate::sm70sched::apply(&mut l[ffmas[x]], &d).map_err(|x| e(&x))?;
    }
    Ok(Built { words: l.iter().flat_map(|i| i.iter().copied()).collect(), registers: 248 + sm70::RESERVED_GPRS })
}
