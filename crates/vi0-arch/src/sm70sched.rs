// Portions adapted from Mesa NAK sm70_encode.rs and calc_instr_deps.rs, Copyright (c) 2022 Collabora, Ltd., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! The scheduling word of an SM70+ instruction (bits 96..128, word 3), as NAK's
//! `set_instr_deps` in sm70_encode.rs places it for SM80 and later (below SM120):
//! delay 105..109, yield 109, write barrier 110..113, read barrier 113..116,
//! wait mask 116..122, reuse mask 122..126. "No barrier" is 7 (`unwrap_or(7)`).
//! Bits 96..105 and 126..128 of word 3 are not written by `set_instr_deps`, and no
//! encoder in the reference sets them either (OpSt puts its offset at 40..64, in word 1).
//! `apply` keeps them as they are only so it does not disturb whatever an encoder left there.
//!
//! # The store that read too early
//! Fact (b), measured on the RTX 4070 (AD104, SM89): a global store wrote another word
//! than its data register's value, twelve times of twelve. This happened whenever the MOV
//! that set that register was the instruction right before the store, with delay 1 or 15
//! alike. With one instruction between them (another MOV, a NOP) the value was right,
//! eight times of eight.
//! What the reference says, from sm80_instr_latencies.rs:
//! - Latency: MOV is `CoupledAlu` and ST is `DecoupledAgu`, so the read-after-write
//!   latency of that pair is 5 cycles.
//! - Delays: calc_delays would give the MOV a delay of at least 5 (`MIN_INSTR_DELAY` is
//!   the floor). It adds a NOP only after instructions whose `exec_latency` > 1, and MOV
//!   and ST both have 1. So the reference would put nothing between the MOV and the store.
//! - Barriers: ST needs a scoreboard (`DecoupledAgu`) but MOV does not. No barrier covers
//!   the MOV's write; the delay alone must.
//! A delay of 15 is well above the 5 the reference asks for, yet it still failed on the
//! card. So the reference does NOT explain fact (b). The cause is unknown, and kernels put
//! a NOP right before every store.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

/// The bits of word 3 that `set_instr_deps` writes: 105..126 => word bits 9..30.
pub const SCHED_MASK: u32 = 0x3FFF_FE00;
/// `wr_bar().unwrap_or(7)` / `rd_bar().unwrap_or(7)`: the value for no barrier.
pub const NO_BARRIER: u8 = 7;
/// The delay `serial` gives every instruction. assign_deps_serial sets no delay, and
/// InstrDeps' default delay is not in the sources given. We use the largest delay,
/// `max_instr_delay` (15), as the safe choice.
pub const SERIAL_DELAY: u8 = 15;

/// A scheduling field out of its range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Delay { delay: u8 },
    WriteBarrier { bar: u8 },
    ReadBarrier { bar: u8 },
    WaitMask { mask: u8 },
    ReuseMask { mask: u8 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Delay { delay } => write!(f, "delay {delay} does not fit 4 bits: at most 15"),
            Error::WriteBarrier { bar } => write!(f, "write barrier {bar} does not exist: barriers are 0 to 5"),
            Error::ReadBarrier { bar } => write!(f, "read barrier {bar} does not exist: barriers are 0 to 5"),
            Error::WaitMask { mask } => write!(f, "wait mask {mask:#x} does not fit 6 bits: at most 0x3f"),
            Error::ReuseMask { mask } => write!(f, "reuse mask {mask:#x} does not fit 4 bits: at most 0xf"),
        }
    }
}

/// One instruction's scheduling fields (NAK's InstrDeps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deps {
    pub delay: u8,
    pub yld: bool,
    pub wr_bar: Option<u8>,
    pub rd_bar: Option<u8>,
    pub wait_mask: u8,
    pub reuse_mask: u8,
}

/// How an instruction takes part in serial scheduling. Which operation stands for each:
/// - `Fixed`: MOV imm, IADD3, SHL (SHF). They are CoupledAlu in the SM80 tables: fixed
///   latency, no scoreboard. S2R is `Decoupled` there and does need a scoreboard, but
///   `serial` treats it the same as Fixed: one destination, sources.
/// - `Compare`: ISETP, CoupledAlu, writing a predicate.
/// - `Load`: LD global, DecoupledAgu.
/// - `Store`: ST global, DecoupledAgu.
/// - `Branch`: BRA. `Exit`: EXIT. Both count as `is_branch`.
/// - `Nop`: NOP, CoupledDisp64, with no sources and no destinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Fixed, Compare, Load, Store, Branch, Exit, Nop }

fn bar(b: Option<u8>, err: fn(u8) -> Error) -> Result<u32, Error> {
    match b {
        None => Ok(NO_BARRIER as u32),
        Some(v) if v <= 5 => Ok(v as u32),
        Some(v) => Err(err(v)),
    }
}

/// Word 3's scheduling bits, as `set_instr_deps` places them; the other bits are 0.
pub fn word(deps: &Deps) -> Result<u32, Error> {
    if deps.delay > 15 { return Err(Error::Delay { delay: deps.delay }); }
    let wr = bar(deps.wr_bar, |bar| Error::WriteBarrier { bar })?;
    let rd = bar(deps.rd_bar, |bar| Error::ReadBarrier { bar })?;
    if deps.wait_mask > 0x3F { return Err(Error::WaitMask { mask: deps.wait_mask }); }
    if deps.reuse_mask > 0xF { return Err(Error::ReuseMask { mask: deps.reuse_mask }); }
    Ok((deps.delay as u32) << 9 | (deps.yld as u32) << 13 | wr << 14 | rd << 17
        | (deps.wait_mask as u32) << 20 | (deps.reuse_mask as u32) << 26)
}

/// The scheduling fields read back from word 3; barrier 7 (and 6) reads as None.
pub fn read(word: u32) -> Deps {
    let b = |v: u32| if v <= 5 { Some(v as u8) } else { None };
    Deps {
        delay: (word >> 9 & 0xF) as u8,
        yld: word >> 13 & 1 == 1,
        wr_bar: b(word >> 14 & 7),
        rd_bar: b(word >> 17 & 7),
        wait_mask: (word >> 20 & 0x3F) as u8,
        reuse_mask: (word >> 26 & 0xF) as u8,
    }
}

/// Replaces the bits in SCHED_MASK of word 3 and keeps all other bits.
pub fn apply(inst: &mut [u32; 4], deps: &Deps) -> Result<(), Error> {
    let w = word(deps)?;
    inst[3] = inst[3] & !SCHED_MASK | w;
    Ok(())
}

/// The Deps that NAK's `assign_deps_serial` gives one straight run of code. The rule:
/// - A running mask `wt` starts at 0 and is never cleared.
/// - Branch and Exit (`is_branch`) wait on all six barriers (0x3f) and set none.
/// - Every other instruction waits on `wt`.
///   - If it has a destination (Fixed, Compare, Load), it sets write barrier 0 and adds
///     bit 0 to `wt`.
///   - If it has a source or a predicate (Fixed, Compare, Load, Store), it sets read
///     barrier 1 and adds bit 1 to `wt`. MOV's immediate counts as a source.
///   - Nop sets neither.
/// - No yield: only BAR, BCLEAR, BSSY and BSYNC get one.
/// - Every instruction gets the delay SERIAL_DELAY (see there).
pub fn serial(kinds: &[Kind]) -> Vec<Deps> {
    let mut wt = 0u8;
    kinds.iter().map(|k| {
        let mut d = Deps { delay: SERIAL_DELAY, yld: false, wr_bar: None, rd_bar: None, wait_mask: 0, reuse_mask: 0 };
        match k {
            Kind::Branch | Kind::Exit => d.wait_mask = 0x3F,
            _ => {
                d.wait_mask = wt;
                if matches!(k, Kind::Fixed | Kind::Compare | Kind::Load) {
                    d.wr_bar = Some(0);
                    wt |= 1;
                }
                if !matches!(k, Kind::Nop) {
                    d.rd_bar = Some(1);
                    wt |= 2;
                }
            }
        }
        d
    }).collect()
}

/// One plain line: delay, yield, barriers, wait mask, reuse mask.
pub fn describe(word: u32) -> String {
    let d = read(word);
    let b = |v: Option<u8>| v.map_or(String::from("none"), |x| format!("{x}"));
    format!("delay {} yield {} write barrier {} read barrier {} wait mask {:#04x} reuse mask {:#x}",
        d.delay, if d.yld { "yes" } else { "no" }, b(d.wr_bar), b(d.rd_bar), d.wait_mask, d.reuse_mask)
}
