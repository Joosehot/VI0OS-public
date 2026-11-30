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
/// champion's no_instruction stall (3.0 % of its samples, at the loop's top) against the loop's
/// size. MEASURED 2026-11-30 (probe-20261130-172308): no_instruction <= 0.03 for loops of 1 to
/// ~64 KB; the loop's size is DISPROVEN as the champion's no_instruction cause.
pub fn build_len(p: &Pattern, out: u64, rounds: u32, per_round: u32) -> Result<Built, Error> {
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
    l.push(sm70fp::imad_imm(10, 10, 256, 11).map_err(|x| e(&x))?);
    l.push(sm70ops::shl_imm(10, 10, 2).map_err(|x| e(&x))?);
    l.push(sm70::mov_imm(0, 0).map_err(|x| e(&x))?);
    let one = 1.0f32.to_bits();
    for r in [a_reg(p, 0), a_reg(p, 1)] {
        l.push(sm70::mov_imm(r, one).map_err(|x| e(&x))?);
    }
    for k in 0..B_REGS {
        for i in 0..2 {
            l.push(sm70::mov_imm(b_reg(p, k, i), one).map_err(|x| e(&x))?);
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
