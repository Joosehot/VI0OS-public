//! SM80+ asynchronous copies (cp.async: LDGSTS, LDGDEPBAR, DEPBAR) and named block barriers
//! (bar.sync / bar.arrive with a barrier number and a thread count), for SM89.
//!
//! Every field is taken from ptxas 12.4 (`ptxas -arch=sm_89`, read back with `nvdisasm -hex`), on
//! two probe kernels (2026-11-29). Bit n is bit n % 32 of word n / 32.
//!
//! - `LDGSTS.E.BYPASS.128 [R9+0x10], [R2.64+0x10]` = 0x0001001002097fae / 0x000fe2000b901c44:
//!   opcode 0..12 = 0xfae; predicate 12..16 (7 = PT; `@!P0` gave 8); shared address 16..24;
//!   global address pair 24..32; global offset 32..44 (0x10; ptxas did not fold 0x3000 or 0x40000
//!   into it, so it is narrow); shared offset 44..64 (0x10, 0x7f0); word 2 = 0x0b901c44, whose
//!   bits 64..70 = 4 are UR4 (the memory descriptor ptxas loads with ULDC.64 UR4, c[0x0][0x118])
//!   and bit 81 = 1 for .ca instead of .cg (BYPASS).
//!   HERE bits 64..70 = 63 (URZ), as VO's own LDG and STG have it there and run on the card with
//!   it (`crate::sm70::store_global_32`, `crate::sm70bits::load_global`). Whether LDGSTS accepts
//!   URZ there HAS NOT BEEN SEEN ON THE CARD.
//! - `LDGDEPBAR` = 0x00000000000079af / 0x000e220000000000: scheduling word: delay 1, yield,
//!   write scoreboard 0 (the group's counter), no waits.
//! - `DEPBAR.LE SB0, n` = 0x0000_8000|n << 6 ... 791a / 0x000fc80000000000: count 38..44,
//!   bit 47 = .LE; scheduling word: delay 4.
//! - `BAR.SYNC.DEFER_BLOCKING id, count` = 0x00..7b1d with id 54..58, count 42..54 (0 = the whole
//!   block), word 2 bit 80 = 1; `BAR.ARV id, count` the same with word 2 bit 77 = 1 instead.
//!   Scheduling word 0x000fec00 for both, which is `crate::sm70sync::BAR_SCHED`.

use alloc::{format, string::String, vec, vec::Vec};
use core::fmt;
use crate::sm70::Inst;

pub const LDGSTS_OPCODE: u32 = 0xfae;
pub const LDGDEPBAR_OPCODE: u32 = 0x9af;
pub const DEPBAR_OPCODE: u32 = 0x91a;
/// LDGDEPBAR's scheduling word as ptxas gives it (scoreboard 0 is the copies' counter).
pub const LDGDEPBAR_SCHED: u32 = 0x000e_2200;
/// DEPBAR's scheduling word as ptxas gives it.
pub const DEPBAR_SCHED: u32 = 0x000f_c800;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    PairUnaligned { reg: u8 },
    Offset { what: &'static str, offset: i32 },
    Barrier { id: u8 },
    Count { count: u32 },
    Depth { n: u8 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} is not a general register (R0 to R254)"),
            Error::PairUnaligned { reg } => write!(f, "a global address pair starts at an even register, got R{reg}"),
            Error::Offset { what, offset } => write!(f, "{what} offset {offset} does not fit its field"),
            Error::Barrier { id } => write!(f, "barrier {id} does not exist: 0 to 15"),
            Error::Count { count } => write!(f, "barrier count {count}: a multiple of 32 below 4096"),
            Error::Depth { n } => write!(f, "DEPBAR count {n}: at most 63"),
        }
    }
}

fn reg(field: &'static str, r: u8) -> Result<u32, Error> {
    if r == 255 { Err(Error::Register { field, reg: r }) } else { Ok(r as u32) }
}

/// LDGSTS.E.BYPASS.128 [shared + shared_offset], [global_pair.64 + global_offset]: 16 bytes from
/// global memory to shared memory, without registers. The shared offset 0 to 0x7FFFF (20 bits),
/// the global offset 0 to 0x7FF (VO only uses 0 to 0x7FF; the field's sign is not known).
pub fn ldgsts_128(shared: u8, shared_offset: i32, global_pair: u8, global_offset: i32) -> Result<Inst, Error> {
    let s = reg("shared address", shared)?;
    let g = reg("global address", global_pair)?;
    reg("global address", global_pair.saturating_add(1))?;
    if global_pair % 2 != 0 {
        return Err(Error::PairUnaligned { reg: global_pair });
    }
    if !(0..=0x7_FFFF).contains(&shared_offset) {
        return Err(Error::Offset { what: "shared", offset: shared_offset });
    }
    if !(0..=0x7FF).contains(&global_offset) {
        return Err(Error::Offset { what: "global", offset: global_offset });
    }
    Ok([
        LDGSTS_OPCODE | 7 << 12 | s << 16 | g << 24,
        global_offset as u32 | (shared_offset as u32) << 12,
        0x0b90_1c40 | 63,
        crate::sm70::nop()[3],
    ])
}

/// UMOV URd, imm (ptxas 12.4, sm_89: `UMOV UR5, 0x14f00000` = 0x14f00000_00057882).
pub const UMOV_OPCODE: u32 = 0x882;

/// UMOV URd, imm32: a uniform register (0..62) set to an immediate.
pub fn umov_imm(ur: u8, imm: u32) -> Result<Inst, Error> {
    if ur > 62 {
        return Err(Error::Register { field: "uniform destination", reg: ur });
    }
    Ok([UMOV_OPCODE | 7 << 12 | (ur as u32) << 16, imm, 0, crate::sm70::nop()[3]])
}

/// The L2 cache policies `createpolicy.fractional.L2::evict_last / evict_first .b64 p, 1.0` give
/// (ptxas 12.4, sm_89): the high word; the low word is 0.
pub const POLICY_EVICT_LAST: u32 = 0x14f0_0000;
pub const POLICY_EVICT_FIRST: u32 = 0x12f0_0000;
/// `createpolicy.fractional.L2::evict_last .b64 p, 0.75` (ptxas 12.4, sm_89: `UMOV UR7, 0x14b00000`).
pub const POLICY_EVICT_LAST_075: u32 = 0x14b0_0000;
/// `createpolicy.fractional.L2::evict_normal .b64 p, 1.0` (ptxas 12.4, sm_89: `UMOV UR11, 0x16f00000`).
pub const POLICY_EVICT_NORMAL: u32 = 0x16f0_0000;

/// LDGSTS.E.BYPASS.128 [shared + offset], desc[URp][global pair + offset]: the copy with the L2
/// cache policy in uniform pair URp (bits 64..69; bit 101 says the descriptor is given), as
/// ptxas writes `cp.async.cg.shared.global.L2::cache_hint`.
pub fn ldgsts_128_policy(shared: u8, shared_offset: i32, global_pair: u8, global_offset: i32, ur: u8) -> Result<Inst, Error> {
    if ur % 2 != 0 || ur > 61 {
        return Err(Error::Register { field: "uniform policy pair", reg: ur });
    }
    let mut i = ldgsts_128(shared, shared_offset, global_pair, global_offset)?;
    i[2] = 0x0b90_1c40 | ur as u32;
    i[3] |= 1 << 5;
    Ok(i)
}

/// LDGDEPBAR: closes the group of copies this thread asked since the last one.
pub fn ldgdepbar() -> Inst {
    [LDGDEPBAR_OPCODE | 7 << 12, 0, 0, LDGDEPBAR_SCHED]
}

/// DEPBAR.LE SB0, n: waits until at most n of this thread's closed groups are still copying.
pub fn depbar_le(n: u8) -> Result<Inst, Error> {
    if n > 63 {
        return Err(Error::Depth { n });
    }
    Ok([DEPBAR_OPCODE | 7 << 12, 0x8000 | (n as u32) << 6, 0, DEPBAR_SCHED])
}

fn bar_fields(id: u8, count: u32) -> Result<u32, Error> {
    if id > 15 {
        return Err(Error::Barrier { id });
    }
    if count % 32 != 0 || count >= 4096 {
        return Err(Error::Count { count });
    }
    Ok((id as u32) << 22 | count << 10)
}

/// BAR.SYNC id, count: waits until `count` threads (0: the whole block) have arrived at barrier id.
pub fn bar_sync(id: u8, count: u32) -> Result<Inst, Error> {
    Ok([crate::sm70sync::BAR_OPCODE | 7 << 12, bar_fields(id, count)?, 1 << 16, crate::sm70sync::BAR_SCHED])
}

/// BAR.ARV id, count: arrives at barrier id and goes on.
pub fn bar_arv(id: u8, count: u32) -> Result<Inst, Error> {
    Ok([crate::sm70sync::BAR_OPCODE | 7 << 12, bar_fields(id, count)?, 1 << 13, crate::sm70sync::BAR_SCHED])
}

/// The barrier number, the count and whether it only arrives, of any BAR (VO's `bar()` reads as
/// barrier 0, the whole block, sync).
pub fn bar_of(inst: &Inst) -> (u8, u32, bool) {
    ((inst[1] >> 22 & 0xF) as u8, inst[1] >> 10 & 0xFFF, inst[2] >> 13 & 1 == 1)
}

pub fn is(inst: &Inst, op: u32) -> bool {
    inst[0] & 0xFFF == op
}

/// LDGSTS: a Store (it reads its shared address register and its global pair); LDGDEPBAR and
/// DEPBAR: Nop. None for other instructions.
pub fn uses(inst: &Inst) -> Option<crate::sm70timed::Uses> {
    use crate::sm70sched::Kind;
    let mut pr = Vec::new();
    let ep = (inst[0] >> 12 & 7) as u8;
    if ep != 7 { pr.push(ep); }
    let (kind, mut r) = if is(inst, LDGSTS_OPCODE) {
        let (s, g) = ((inst[0] >> 16 & 0xFF) as u8, (inst[0] >> 24 & 0xFF) as u8);
        (Kind::Store, vec![s, g, g.wrapping_add(1)])
    } else if is(inst, LDGDEPBAR_OPCODE) || is(inst, DEPBAR_OPCODE) || is(inst, UMOV_OPCODE) {
        (Kind::Nop, Vec::new())
    } else if is(inst, ATOMS_ARRIVE_OPCODE) {
        let (d, a) = ((inst[0] >> 16 & 0xFF) as u8, (inst[0] >> 24 & 0xFF) as u8);
        let w: Vec<u8> = if d == 255 { Vec::new() } else { vec![d, d + 1] };
        return Some(crate::sm70timed::Uses { kind: Kind::Load, reads: [a].into_iter().filter(|&x| x != 255).collect(), writes: w, pred_reads: pr, pred_writes: Vec::new() });
    } else if is(inst, ARRIVES_OPCODE) {
        (Kind::Store, vec![(inst[0] >> 24 & 0xFF) as u8])
    } else {
        return None;
    };
    r.retain(|&x| x != 255);
    Some(crate::sm70timed::Uses { kind, reads: r, writes: Vec::new(), pred_reads: pr, pred_writes: Vec::new() })
}

/// After scheduling: LDGDEPBAR and DEPBAR get ptxas's scheduling words.
pub fn finish(code: &mut [Inst]) {
    for inst in code.iter_mut() {
        if is(inst, LDGDEPBAR_OPCODE) {
            inst[3] = LDGDEPBAR_SCHED;
        } else if is(inst, DEPBAR_OPCODE) {
            inst[3] = DEPBAR_SCHED;
        }
    }
}

pub fn describe(inst: &Inst) -> Option<String> {
    if is(inst, LDGSTS_OPCODE) {
        return Some(format!("LDGSTS.E.BYPASS.128 [R{}+{:#x}], [R{}.64+{:#x}]", inst[0] >> 16 & 0xFF, inst[1] >> 12, inst[0] >> 24 & 0xFF, inst[1] & 0xFFF));
    }
    if is(inst, LDGDEPBAR_OPCODE) {
        return Some("LDGDEPBAR".into());
    }
    if is(inst, DEPBAR_OPCODE) {
        return Some(format!("DEPBAR.LE SB0, {:#x}", inst[1] >> 6 & 0x3F));
    }
    if is(inst, ATOMS_ARRIVE_OPCODE) {
        return Some(format!("ATOMS.ARRIVE.64 R{}, [R{}+{:#x}]", inst[0] >> 16 & 0xFF, inst[0] >> 24 & 0xFF, inst[1] >> 8));
    }
    if is(inst, ARRIVES_OPCODE) {
        return Some(format!("ARRIVES.LDGSTSBAR.64 [R{}+{:#x}]", inst[0] >> 24 & 0xFF, inst[1] >> 8));
    }
    if crate::sm70sync::is_bar(inst) {
        let (id, count, arv) = bar_of(inst);
        return Some(format!("BAR.{} {id:#x}, {count:#x}", if arv { "ARV" } else { "SYNC" }));
    }
    None
}

/// ATOMG.E.INC.STRONG.GPU dst, [address_lo.64 + offset], limit: dst = the old word; the word
/// becomes old >= limit ? 0 : old + 1. `crate::sm70sync::atom_add_global_32` with the atom op at
/// bits 87..91 = 3: ptxas 12.4 gave word 2 = 0x099ee1c4 for inc and 0x081ee1c4 for add
/// (`atom.global.inc.u32` / `.add.u32`, 2026-11-29), which differ only there. NOT RUN ON THE CARD.
pub fn atom_inc_global_32(dst: u8, address_lo: u8, offset: i32, limit: u8) -> Result<Inst, crate::sm70sync::Error> {
    let mut i = crate::sm70sync::atom_add_global_32(dst, address_lo, offset, limit)?;
    i[2] |= 3 << 23;
    Ok(i)
}

// MBARRIERS (shared-memory barriers with a phase), as ptxas 12.4 builds them for sm_89
// (2026-11-29, `mbarrier.init/arrive/test_wait.parity` and `cp.async.mbarrier.arrive.noinc`):
// - init(count): `STS.64 [bar], {0x40000000 - count, 0x80000000 - count}` (count 1 gave
//   0x3fffffff, 0x7fffffff; count 8 gave 0x3ffffff8, 0x7ffffff8);
// - arrive: `ATOMS.ARRIVE.64 Rd, [Ra+off]` = 0x00100800ff047f8c / 0x001e24000c80043f
//   (opcode 0xf8c, dst 16..24, address 24..32, offset 40..64, word 2 0x0c80043f);
// - arrive when this thread's earlier LDGSTS have landed: `ARRIVES.LDGSTSBAR.64 [Ra+off]` =
//   0x00100000ff0079b0 / 0x000fe20008000a3f (opcode 0x9b0); ptxas puts four `@!PT LDS RZ, [RZ]`
//   (0x00000000fffff984 / 0x000fe20000000800) before it and a NOP after it;
// - test_wait.parity p: `LDS R, [bar + 4]` and bit 31 of it: phase p is done when bit 31 != p.
// NONE OF THEM HAS RUN ON THE CARD.

pub const ATOMS_ARRIVE_OPCODE: u32 = 0xf8c;
pub const ARRIVES_OPCODE: u32 = 0x9b0;

/// The two words `mbarrier.init(count)` stores.
pub fn mbar_init_words(count: u32) -> [u32; 2] {
    [0x4000_0000 - count, 0x8000_0000 - count]
}

fn shared_off(offset: i32) -> Result<u32, Error> {
    if !(0..=0x7F_FFFF).contains(&offset) {
        return Err(Error::Offset { what: "shared", offset });
    }
    Ok((offset as u32) << 8)
}

/// ATOMS.ARRIVE.64 dst, [address + offset] (dst 255: the old state is not kept).
pub fn atoms_arrive(dst: u8, address: u8, offset: i32) -> Result<Inst, Error> {
    Ok([ATOMS_ARRIVE_OPCODE | 7 << 12 | (dst as u32) << 16 | (address as u32) << 24, shared_off(offset)?, 0x0c80_043f, crate::sm70::nop()[3]])
}

/// ARRIVES.LDGSTSBAR.64 [address + offset].
pub fn arrives_ldgsts(address: u8, offset: i32) -> Result<Inst, Error> {
    Ok([ARRIVES_OPCODE | 7 << 12 | (address as u32) << 24, shared_off(offset)?, 0x0800_0a3f, crate::sm70::nop()[3]])
}

/// `@!PT LDS RZ, [RZ]`: never runs; ptxas's padding before ARRIVES.
pub fn never_lds() -> Inst {
    [0xffff_f984, 0, 0x0000_0800, 0x000f_e200]
}

/// An mbarrier's arrive on its two words (lo, hi), the interpreter's model of the words ptxas's
/// init writes and its test_wait reads: lo = 0x40000000 - (arrivals still due), hi = phase << 31 |
/// (0x80000000 - count); the last arrival flips the phase and starts the next.
pub fn mbar_arrive(lo: u32, hi: u32) -> (u32, u32) {
    let count = 0x8000_0000 - (hi & 0x7FFF_FFFF);
    let due = 0x4000_0000u32.wrapping_sub(lo).wrapping_sub(1);
    if due == 0 {
        (0x4000_0000 - count, hi ^ 0x8000_0000)
    } else {
        (0x4000_0000 - due, hi)
    }
}
