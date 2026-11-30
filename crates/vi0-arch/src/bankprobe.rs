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
}

/// The probes, by number (`vi0os cubin champion --bankprobe N`).
pub const PATTERNS: [Pattern; 6] = [
    Pattern { a_bank: 2, b_bank: 0, c_bank: 1, reuse_a: true },  // 0: a kept; b, c differ by % 2 and % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 2, reuse_a: true },  // 1: a kept; b, c the same % 2, not % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 0, reuse_a: true },  // 2: a kept; b, c the same % 4
    Pattern { a_bank: 2, b_bank: 0, c_bank: 1, reuse_a: false }, // 3: no reuse; a, b, c all differ % 4
    Pattern { a_bank: 0, b_bank: 0, c_bank: 0, reuse_a: false }, // 4: no reuse; a, b, c the same % 4
    Pattern { a_bank: 1, b_bank: 3, c_bank: 1, reuse_a: false }, // 5: no reuse; a, b, c the same % 2, a = c % 4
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
fn b_reg(p: &Pattern, k: u32) -> u8 { (32 + 4 * k + p.b_bank as u32) as u8 }
fn c_reg(p: &Pattern, j: u32) -> u8 { (64 + 4 * j + p.c_bank as u32) as u8 }

/// The word every thread stores: chain 0 after `rounds` rounds (4 FFMAs of 1 * 1 + c a round).
pub fn expected(rounds: u32) -> u32 {
    (4.0f32 * rounds as f32).to_bits()
}

/// The probe kernel: thread i stores chain 0 at out + 4 i; blocks [512, 512] of [16, 16].
pub fn build(p: &Pattern, out: u64, rounds: u32) -> Result<Built, Error> {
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
        l.push(sm70::mov_imm(b_reg(p, k), one).map_err(|x| e(&x))?);
    }
    for j in 0..CHAINS {
        l.push(sm70::mov_imm(c_reg(p, j), 0).map_err(|x| e(&x))?);
    }
    let top = l.len();
    let mut ffmas = Vec::new();
    for i in 0..PER_ROUND {
        let j = i % CHAINS;
        let k = (i + i / CHAINS) % B_REGS;
        ffmas.push(l.len());
        l.push(sm70fp::ffma(c_reg(p, j), a_reg(p, i), b_reg(p, k), c_reg(p, j)).map_err(|x| e(&x))?);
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
