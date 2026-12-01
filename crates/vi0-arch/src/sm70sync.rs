// Portions adapted from Mesa NAK sm70_encode.rs, Copyright (c) 2022 Collabora, Ltd., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! The block barrier (OpBar) and the global atomic add (OpAtom), as NAK's `sm70_encode.rs` encodes
//! them for SM89 (`e.sm >= 73` true, `e.sm >= 90` false). Bit n is bit n % 32 of word n / 32.
//! Both set the always-true predicate (set_pred: 12..15 = 7, 15 = 0) and `crate::sm70::nop()[3]`
//! as the scheduling word. Neither has run on the card yet.

use alloc::{format, string::String, vec, vec::Vec};
use core::fmt;
use crate::sm70::Inst;

/// OpBar's opcode (bits 0..12).
pub const BAR_OPCODE: u32 = 0xb1d;
/// OpAtom's opcode in global memory (bits 0..12).
pub const ATOM_OPCODE: u32 = 0x9a8;

/// What did not fit an instruction field, or a scheduling word that could not be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    PairUnaligned { reg: u8 },
    Offset { offset: i32 },
    Sched(crate::sm70sched::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} is not a general register: registers are R0 to R254"),
            Error::PairUnaligned { reg } => write!(f, "address register pair must start at an even register, got R{reg}"),
            Error::Offset { offset } => write!(f, "offset {offset} does not fit the signed 24-bit field 40..64"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
        }
    }
}

fn reg(field: &'static str, r: u8) -> Result<u32, Error> {
    if r == 255 { Err(Error::Register { field, reg: r }) } else { Ok(r as u32) }
}

/// OpBar: `e.set_opcode(0xb1d)` and set_pred (12..15 = 7); the reference sets no other field.
pub fn bar() -> Inst {
    [BAR_OPCODE | 7 << 12, 0, 0, crate::sm70::nop()[3]]
}

/// OpAtom, global, AtomOp::Add, AtomType::U32, with a destination (the value before the add):
/// opcode 0..12 = 0x9a8; dst 16..24 (set_dst); address 24..32 (set_reg_addr(24..32, addr, 70): bit
/// 70 = 1, a 64-bit address in a register pair; the minions left it out and it was added by hand
/// from the reference) and bit 72 = 1 (set_ureg_addr(64, zero, 72): the zero UGPR counts as 64 bits); data 32..40 (set_reg_src); offset 40..64 (signed 24 bits); zero UGPR 63 at 64..70
/// (set_ureg_src, no uniform address); atom type 73..76 = 0 (U32); set_mem_order 77..81 = 7 and
/// eviction 84..87 = 1, as load_global_32; pred dst 81..84 = 7 (none); atom op 87..91 = 0 (Add);
/// bit 91 = 1 (UGPR mode, sm >= 73).
pub fn atom_add_global_32(dst: u8, address_lo: u8, offset: i32, data: u8) -> Result<Inst, Error> {
    let d = reg("dst", dst)?;
    let lo = reg("address", address_lo)?;
    reg("address", address_lo.saturating_add(1))?;
    let v = reg("data", data)?;
    if address_lo % 2 != 0 {
        return Err(Error::PairUnaligned { reg: address_lo });
    }
    if !(-0x80_0000..=0x7F_FFFF).contains(&offset) {
        return Err(Error::Offset { offset });
    }
    Ok([
        ATOM_OPCODE | 7 << 12 | d << 16 | lo << 24,
        v | ((offset as u32) & 0xFF_FFFF) << 8,
        63 | 1 << 6 | 1 << 8 | 7 << 13 | 7 << 17 | 1 << 20 | 1 << 27,
        crate::sm70::nop()[3],
    ])
}

/// Opcode bits 0..12 are BAR_OPCODE.
pub fn is_bar(inst: &Inst) -> bool { inst[0] & 0xFFF == BAR_OPCODE }

/// Opcode bits 0..12 are ATOM_OPCODE.
pub fn is_atom(inst: &Inst) -> bool { inst[0] & 0xFFF == ATOM_OPCODE }

/// BAR: Kind::Nop, no registers. ATOM: Kind::Load, reads the address pair and data, writes dst.
/// The execution predicate (12..15) is read unless it is PT; RZ is not listed. None otherwise.
pub fn uses(inst: &Inst) -> Option<crate::sm70timed::Uses> {
    use crate::sm70sched::Kind;
    let mut pr = Vec::new();
    let ep = (inst[0] >> 12 & 7) as u8;
    if ep != 7 { pr.push(ep); }
    let (kind, mut r, mut w) = if is_bar(inst) {
        (Kind::Nop, Vec::new(), Vec::new())
    } else if is_atom(inst) {
        let s0 = (inst[0] >> 24 & 0xFF) as u8;
        (Kind::Load, vec![s0, s0.wrapping_add(1), (inst[1] & 0xFF) as u8], vec![(inst[0] >> 16 & 0xFF) as u8])
    } else {
        return None;
    };
    r.retain(|&x| x != 255);
    w.retain(|&x| x != 255);
    Some(crate::sm70timed::Uses { kind, reads: r, writes: w, pred_reads: pr, pred_writes: Vec::new() })
}

/// The scheduling word a barrier must carry: delay 6, yield, no scoreboard barrier written, read
/// or waited on. MEASURED ON THE CARD (run 45, a test luck cannot pass: one warp stores a marker,
/// counts to 20000 and stores the good word, the other waits at the barrier, all read after it):
/// with this word every one of 1024 threads read the good word, in 4 of 4 launches; with yield
/// and "wait for every barrier" (mask 0x3F) and the delay NAK's scheduling gave, the warp that
/// arrived first read the marker in 4 of 4: it had not been held. Bit 80 of the instruction made
/// no difference either way.
pub const BAR_SCHED: u32 = 6 << 9 | 1 << 13 | 7 << 14 | 7 << 17;

/// After scheduling: every barrier gets `BAR_SCHED` as its whole scheduling word. Other
/// instructions are not touched.
pub fn finish(code: &mut [Inst]) -> Result<(), Error> {
    for inst in code.iter_mut().filter(|i| is_bar(i)) {
        inst[3] = BAR_SCHED;
    }
    Ok(())
}

/// "BAR.SYNC" or "ATOMG.ADD R5, [R2.64+0x10], R7"; None for other instructions.
pub fn describe(inst: &Inst) -> Option<String> {
    if is_bar(inst) { return Some("BAR.SYNC".into()); }
    if !is_atom(inst) { return None; }
    let off = (((inst[1] >> 8) << 8) as i32) >> 8;
    let o = if off < 0 { format!("-{:#x}", -(off as i64)) } else { format!("+{off:#x}") };
    Some(format!("ATOMG.ADD R{}, [R{}.64{o}], R{}", inst[0] >> 16 & 0xFF, inst[0] >> 24 & 0xFF, inst[1] & 0xFF))
}
