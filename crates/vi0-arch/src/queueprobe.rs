//! Small kernels that ask the card one question each about what the Lightning work queue uses
//! and nothing else did before it: the atomic add, and instructions with an execution predicate
//! (a store, a shared store, EXIT, the atomic add). Run 42: every kernel with the work queue
//! computed something else than the processor, with no exception; these kernels say which of
//! its parts does not do on the card what the interpreter does.
//!
//! Every kernel is launched as `BLOCKS` blocks of `THREADS` threads in x.

use alloc::{format, string::String, vec::Vec};

use crate::sm70::{self, Inst};
use crate::sm70bits;
use crate::sm70ops::{self, Cmp};
use crate::sm70sync;

pub const BLOCKS: u32 = 16;
pub const THREADS: u32 = 64;

fn done(mut l: Vec<Inst>, with_barrier: bool) -> Result<Vec<u32>, String> {
    crate::sm70timed::apply(&mut l).map_err(|e| format!("scheduling: {e}"))?;
    if with_barrier {
        sm70sync::finish(&mut l).map_err(|e| format!("the barrier's scheduling: {e}"))?;
    }
    Ok(l.concat())
}

fn s<T, E: core::fmt::Display>(r: Result<T, E>) -> Result<T, String> {
    r.map_err(|e| format!("{e}"))
}

/// The thread's number over the whole grid into R9 (block * THREADS + thread), R0 the thread's index in its block.
fn number(l: &mut Vec<Inst>) -> Result<(), String> {
    l.push(s(sm70ops::s2r(0, sm70ops::SV_TID_X))?);
    l.push(s(sm70ops::s2r(9, sm70ops::SV_CTAID_X))?);
    l.push(s(crate::sm70fp::imad_imm(9, 9, THREADS, 0))?);
    Ok(())
}

/// A store of register `value` at `base + 4 * R(index)`, with the NOP before it. Uses R6:R7 and R5.
fn store_at(l: &mut Vec<Inst>, base: u64, index: u8, value: u8) -> Result<(), String> {
    l.push(s(sm70ops::shl_imm(5, index, 2))?);
    l.push(s(sm70::mov_imm(6, base as u32))?);
    l.push(s(sm70ops::iadd3(6, 6, 5))?);
    l.push(s(sm70::mov_imm(7, (base >> 32) as u32))?);
    l.push(sm70::nop());
    l.push(s(sm70::store_global_32(6, value, 0))?);
    Ok(())
}

/// 1. THE ATOMIC ADD. Every thread adds 1 to the word at `counter` and stores the value it got
/// back at `out + 4 * that value`. Right: the counter ends at BLOCKS * THREADS and out[i] = i
/// for every i below that (every number handed out exactly once).
pub fn atomic(counter: u64, out: u64) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    l.push(s(sm70::mov_imm(2, counter as u32))?);
    l.push(s(sm70::mov_imm(3, (counter >> 32) as u32))?);
    l.push(s(sm70::mov_imm(16, 1))?);
    l.push(s(sm70sync::atom_add_global_32(10, 2, 0, 16))?);
    store_at(&mut l, out, 10, 10)?;
    l.push(sm70::exit());
    done(l, false)
}

/// 2. A STORE WITH A PREDICATE. Every thread stores 0x1111 at out[its number]; then only thread 0
/// of each block (predicate "index < 1") stores 0x2222 there. Right: 0x2222 at each block's first
/// word, 0x1111 at all others.
pub fn predicated_store(out: u64) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    number(&mut l)?;
    l.push(s(sm70::mov_imm(12, 0x1111))?);
    store_at(&mut l, out, 9, 12)?;
    l.push(s(sm70ops::isetp_imm(3, Cmp::Lt, false, 0, 1))?);
    l.push(s(sm70::mov_imm(13, 0x2222))?);
    l.push(sm70::nop());
    l.push(s(sm70ops::predicated(s(sm70::store_global_32(6, 13, 0))?, 3, false))?);
    l.push(sm70::exit());
    done(l, false)
}

/// 3. A SHARED STORE WITH A PREDICATE, as the queue's taker does it. Thread 0 of each block
/// stores 0x700 + its block's index to shared word 0 (predicated NOP, predicated shared store);
/// all pass a barrier, load shared word 0 and store it at out[their number]. Right: every thread
/// of block b stored 0x700 + b.
pub fn predicated_shared(out: u64) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    number(&mut l)?;
    l.push(s(sm70ops::s2r(11, sm70ops::SV_CTAID_X))?);
    l.push(s(sm70ops::iadd3_imm(11, 11, 0x700))?);
    l.push(s(sm70ops::isetp_imm(3, Cmp::Lt, false, 0, 1))?);
    l.push(s(sm70ops::predicated(sm70::nop(), 3, false))?);
    l.push(s(sm70ops::predicated(s(sm70bits::store_shared_32(None, 11, 0))?, 3, false))?);
    l.push(sm70sync::bar());
    l.push(s(sm70bits::load_shared_32(12, None, 0))?);
    store_at(&mut l, out, 9, 12)?;
    l.push(sm70::exit());
    done(l, true)
}

/// 4. EXIT WITH A PREDICATE. Threads whose index is THREADS / 2 or more exit by a predicated
/// EXIT; the others store 0x3333 at out[their number]. Right: 0x3333 in the first half of every
/// block, the words of the second half untouched.
pub fn predicated_exit(out: u64) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    number(&mut l)?;
    l.push(s(sm70ops::isetp_imm(0, Cmp::Ge, false, 0, THREADS / 2))?);
    l.push(s(sm70ops::predicated(sm70::exit(), 0, false))?);
    l.push(s(sm70::mov_imm(12, 0x3333))?);
    store_at(&mut l, out, 9, 12)?;
    l.push(sm70::exit());
    done(l, false)
}

/// 5. THE ATOMIC ADD WITH A PREDICATE, as the queue's taker does it. Only thread 0 of each block
/// adds 1 to the word at `counter`, and stores what it got back at out[that value] + 0x500.
/// Right: the counter ends at BLOCKS and out[0..BLOCKS] = 0x500 + i.
pub fn predicated_atomic(counter: u64, out: u64) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    number(&mut l)?;
    l.push(s(sm70::mov_imm(2, counter as u32))?);
    l.push(s(sm70::mov_imm(3, (counter >> 32) as u32))?);
    l.push(s(sm70::mov_imm(16, 1))?);
    l.push(s(sm70::mov_imm(10, 0xFFFF))?);
    l.push(s(sm70ops::isetp_imm(3, Cmp::Lt, false, 0, 1))?);
    l.push(s(sm70ops::predicated(s(sm70sync::atom_add_global_32(10, 2, 0, 16))?, 3, false))?);
    // Only the taker stores: the others leave by a branch over the store.
    l.push(s(sm70ops::iadd3_imm(12, 10, 0x500))?);
    let skip = l.len();
    l.push(sm70::nop());
    store_at(&mut l, out, 10, 12)?;
    let end = l.len();
    l.push(sm70::exit());
    l[skip] = s(sm70ops::bra(16 * (end as i32 - skip as i32 - 1), Some((3, true))))?;
    done(l, false)
}

/// 6. THE QUEUE'S LOOP in small: each block takes numbers from the counter until the number is
/// `items` or more (thread 0 takes with the predicated atomic add and shares it through shared
/// word 0 and a barrier; all exit by the predicated EXIT), and for each number every thread adds
/// 1 to nothing but stores 0x9000 + the number at out[number * THREADS + its index]. Right:
/// out[i] = 0x9000 + i / THREADS for every i below items * THREADS, and the counter ends at
/// items + BLOCKS.
pub fn queue_loop(counter: u64, out: u64, items: u32) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    l.push(s(sm70ops::s2r(0, sm70ops::SV_TID_X))?);
    l.push(s(sm70::mov_imm(2, counter as u32))?);
    l.push(s(sm70::mov_imm(3, (counter >> 32) as u32))?);
    l.push(s(sm70::mov_imm(16, 1))?);
    l.push(s(sm70ops::isetp_imm(3, Cmp::Lt, false, 0, 1))?);
    let item = l.len();
    l.push(s(sm70ops::predicated(s(sm70sync::atom_add_global_32(10, 2, 0, 16))?, 3, false))?);
    l.push(s(sm70ops::predicated(sm70::nop(), 3, false))?);
    l.push(s(sm70ops::predicated(s(sm70bits::store_shared_32(None, 10, 0))?, 3, false))?);
    l.push(sm70sync::bar());
    l.push(s(sm70bits::load_shared_32(10, None, 0))?);
    l.push(s(sm70ops::isetp_imm(0, Cmp::Ge, false, 10, items))?);
    l.push(s(sm70ops::predicated(sm70::exit(), 0, false))?);
    l.push(s(crate::sm70fp::imad_imm(9, 10, THREADS, 0))?);
    l.push(s(sm70ops::iadd3_imm(12, 10, 0x9000))?);
    store_at(&mut l, out, 9, 12)?;
    l.push(sm70sync::bar());
    let at = l.len();
    l.push(s(sm70ops::bra(16 * (item as i32 - at as i32 - 1), None))?);
    l.push(sm70::exit());
    done(l, true)
}

/// How `queue_loop_with` is varied, to find what in the queue's loop the card does differently
/// (run 43: probes 1 to 5 right; in probe 6 the second warp of every block stored nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// The item's register (R10) is set to 0 at the start (on the card a register holds anything
    /// until it is written; in the interpreter it is 0).
    pub init: bool,
    /// The taker's instructions and the exit are reached by branches (BRA with a predicate, run
    /// and right on the card) instead of carrying execution predicates themselves.
    pub by_branch: bool,
    /// One pass only: no exit check and no jump back.
    pub once: bool,
}

/// Probe 6 with variations. Besides out, every thread stores what it read as the item on its
/// FIRST pass at `seen + 4 * (block * THREADS + index)`, before the exit check.
pub fn queue_loop_with(counter: u64, out: u64, seen: u64, items: u32, v: Variant) -> Result<Vec<u32>, String> {
    let mut l = Vec::new();
    l.push(s(sm70ops::s2r(0, sm70ops::SV_TID_X))?);
    l.push(s(sm70ops::s2r(14, sm70ops::SV_CTAID_X))?);
    l.push(s(crate::sm70fp::imad_imm(14, 14, THREADS, 0))?);
    l.push(s(sm70::mov_imm(2, counter as u32))?);
    l.push(s(sm70::mov_imm(3, (counter >> 32) as u32))?);
    l.push(s(sm70::mov_imm(16, 1))?);
    l.push(s(sm70::mov_imm(15, 0))?);
    if v.init {
        l.push(s(sm70::mov_imm(10, 0))?);
    }
    l.push(s(sm70ops::isetp_imm(3, Cmp::Lt, false, 0, 1))?);
    let item = l.len();
    let mut patches: Vec<(usize, usize, Option<(u8, bool)>)> = Vec::new();
    if v.by_branch {
        // Not the taker: over the taker's three instructions.
        let skip = l.len();
        l.push(sm70::nop());
        l.push(s(sm70sync::atom_add_global_32(10, 2, 0, 16))?);
        l.push(sm70::nop());
        l.push(s(sm70bits::store_shared_32(None, 10, 0))?);
        patches.push((skip, l.len(), Some((3, true))));
    } else {
        l.push(s(sm70ops::predicated(s(sm70sync::atom_add_global_32(10, 2, 0, 16))?, 3, false))?);
        l.push(s(sm70ops::predicated(sm70::nop(), 3, false))?);
        l.push(s(sm70ops::predicated(s(sm70bits::store_shared_32(None, 10, 0))?, 3, false))?);
    }
    l.push(sm70sync::bar());
    l.push(s(sm70bits::load_shared_32(10, None, 0))?);
    // What was read, on the first pass only.
    l.push(s(sm70ops::isetp_imm(1, Cmp::Lt, false, 15, 1))?);
    let not_first = l.len();
    l.push(sm70::nop());
    store_at(&mut l, seen, 14, 10)?;
    patches.push((not_first, l.len(), Some((1, true))));
    l.push(s(sm70ops::iadd3_imm(15, 15, 1))?);
    let mut to_end: Option<usize> = None;
    if !v.once {
        l.push(s(sm70ops::isetp_imm(0, Cmp::Ge, false, 10, items))?);
        if v.by_branch {
            to_end = Some(l.len());
            l.push(sm70::nop());
        } else {
            l.push(s(sm70ops::predicated(sm70::exit(), 0, false))?);
        }
    }
    l.push(s(crate::sm70fp::imad_imm(9, 10, THREADS, 0))?);
    l.push(s(sm70ops::iadd3_imm(12, 10, 0x9000))?);
    store_at(&mut l, out, 9, 12)?;
    if !v.once {
        l.push(sm70sync::bar());
        let at = l.len();
        l.push(s(sm70ops::bra(16 * (item as i32 - at as i32 - 1), None))?);
    }
    let end = l.len();
    l.push(sm70::exit());
    if let Some(at) = to_end {
        patches.push((at, end, Some((0, false))));
    }
    for (at, target, pred) in patches {
        l[at] = s(sm70ops::bra(16 * (target as i32 - at as i32 - 1), pred))?;
    }
    done(l, true)
}

/// How the barrier of `barrier_test` is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarForm {
    /// Bit 80 of the instruction set (the reference encoder leaves it 0).
    pub bit_80: bool,
    /// The scheduling word: false = VO's (NAK's real scheduling, then yield and "wait for every
    /// barrier" by `sm70sync::finish`); true = delay 6, yield, no wait, nothing else.
    pub plain_sched: bool,
}

/// THE BARRIER, asked so that the answer cannot be luck (runs 43 and 44: the two warps of a
/// block read different words after the barrier, now and then). One warp of each block (warp
/// `slow`: threads 0..31 or 32..63) stores a MARKER to shared word 0, then counts to `spin` in a
/// loop, then stores `good` there; the other warp does nothing before the barrier. All pass the
/// barrier, load shared word 0 and store it at out[block * THREADS + index]. Right: every thread
/// stored `good`. A thread that stored the marker (or anything else) passed the barrier before
/// the slow warp arrived.
pub fn barrier_test(out: u64, slow: u8, spin: u32, good: u32, form: BarForm) -> Result<Vec<u32>, String> {
    const MARKER: u32 = 0x0BAD_0BAD;
    let mut l = Vec::new();
    number(&mut l)?;
    // P1: this thread is of the slow warp.
    l.push(s(sm70ops::isetp_imm(1, if slow == 0 { Cmp::Lt } else { Cmp::Ge }, false, 0, THREADS / 2))?);
    let skip = l.len();
    l.push(sm70::nop());
    l.push(s(sm70::mov_imm(11, MARKER))?);
    l.push(sm70::nop());
    l.push(s(sm70bits::store_shared_32(None, 11, 0))?);
    l.push(s(sm70::mov_imm(20, 0))?);
    let top = l.len();
    l.push(s(sm70ops::iadd3_imm(20, 20, 1))?);
    l.push(s(sm70ops::isetp_imm(0, Cmp::Lt, false, 20, spin))?);
    let at = l.len();
    l.push(s(sm70ops::bra(16 * (top as i32 - at as i32 - 1), Some((0, false))))?);
    l.push(s(sm70::mov_imm(11, good))?);
    l.push(sm70::nop());
    l.push(s(sm70bits::store_shared_32(None, 11, 0))?);
    let after = l.len();
    l[skip] = s(sm70ops::bra(16 * (after as i32 - skip as i32 - 1), Some((1, true))))?;
    let bar_at = l.len();
    let mut bar = sm70sync::bar();
    if form.bit_80 {
        bar[2] |= 1 << 16;
    }
    l.push(bar);
    l.push(s(sm70bits::load_shared_32(12, None, 0))?);
    store_at(&mut l, out, 9, 12)?;
    l.push(sm70::exit());
    crate::sm70timed::apply(&mut l).map_err(|e| format!("scheduling: {e}"))?;
    if form.plain_sched {
        // Delay 6, yield, no barrier written, read or waited on.
        l[bar_at][3] = 6 << 9 | 1 << 13 | 7 << 14 | 7 << 17;
    } else {
        sm70sync::finish(&mut l).map_err(|e| format!("the barrier's scheduling: {e}"))?;
    }
    Ok(l.concat())
}
