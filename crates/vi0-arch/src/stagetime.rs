//! Where a thread's time goes: the thread reads its SM's cycle counter at the END of each stage
//! of a kernel and adds the cycles since its last reading to that stage's register.
//!
//! The counter is the one `vi0os card` has read since run 35 with CS2R (system value 0x50); here
//! its low 32 bits (they wrap every 1.5 s at 2.7 GHz; a difference of two readings is right as
//! long as less than that lies between them, and a stage's sum as long as it stays below 2^32).
//!
//! WHAT IT MEASURES: the time that passed for this thread between two points of its code, the
//! time it stood waiting included (for a load's data, for a barrier, for its turn on the SM).
//! A load asked for in one stage and waited for in a later one counts in the later one.

use alloc::vec::Vec;

use crate::sm70::Inst;
use crate::sm70bits::{self, Logic};
use crate::sm70ops;

/// CS2R's opcode (bits 0..12).
pub const CS2R_OPCODE: u32 = 0x805;

/// The low 32 bits of the SM's cycle counter into `dst`: CS2R (sm70_encode.rs OpCS2R: opcode
/// 0x805, the destination at 16..24, the system value at 72..80 = 0x50, bit 80 = 0 for 32 bits).
/// The 64-bit form ran on the card in runs 35 to 48.
pub fn clock(dst: u8) -> Inst {
    [CS2R_OPCODE | 7 << 12 | (dst as u32) << 16, 0, 0x50 << 8, crate::sm70::nop()[3]]
}

/// Is this the clock read?
pub fn is_clock(inst: &Inst) -> bool {
    inst[0] & 0xFFF == CS2R_OPCODE
}

/// The registers a kernel gives to the timing: the reading, a scratch, and minus the last reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regs {
    pub now: u8,
    pub tmp: u8,
    pub minus_last: u8,
}

/// The first reading, before the first stage: 3 instructions.
pub fn start(l: &mut Vec<Inst>, r: Regs) -> Result<(), sm70bits::Error> {
    l.push(clock(r.now));
    l.push(sm70bits::lop_imm(r.minus_last, r.now, 0xFFFF_FFFF, Logic::Xor)?);
    l.push(sm70ops::iadd3_imm(r.minus_last, r.minus_last, 1).map_err(|_| sm70bits::Error::Words { words: 0 })?);
    Ok(())
}

/// The end of a stage: the cycles since the last reading are added to `stage`. 5 instructions.
pub fn end(l: &mut Vec<Inst>, r: Regs, stage: u8) -> Result<(), sm70bits::Error> {
    let o = |_: sm70ops::Error| sm70bits::Error::Words { words: 0 };
    l.push(clock(r.now));
    l.push(sm70ops::iadd3(r.tmp, r.now, r.minus_last).map_err(o)?);
    l.push(sm70ops::iadd3(stage, stage, r.tmp).map_err(o)?);
    l.push(sm70bits::lop_imm(r.minus_last, r.now, 0xFFFF_FFFF, Logic::Xor)?);
    l.push(sm70ops::iadd3_imm(r.minus_last, r.minus_last, 1).map_err(o)?);
    Ok(())
}
