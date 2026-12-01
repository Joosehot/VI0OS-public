// Portions adapted from Mesa NAK calc_instr_deps.rs and sm70.rs, Copyright (c) 2022 Collabora, Ltd., MIT; sm80_instr_latencies.rs, Copyright (c) 2025 Red Hat, MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! Scheduling words of a whole SM80+ (Ada, SM89) kernel as NAK's non-serial path gives them:
//! `assign_barriers` and `calc_delays` of calc_instr_deps.rs, with the latencies of sm70.rs
//! (ShaderModel70) and sm80_instr_latencies.rs (SM80Latency). Fact (d): a wrong scheduling
//! word gives a wrong result, not an exception, so every kernel built with it must be checked
//! by its result.

use alloc::{format, string::String, vec, vec::Vec};
use core::fmt;
use crate::sm70::Inst;
use crate::sm70sched::{Deps, Kind};

/// What made a kernel impossible to schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownOpcode { opcode: u32 },
    BranchOffset { index: usize, offset_bytes: i64 },
    TargetOutside { index: usize, target: i64, len: usize },
    DelayTooLarge { index: usize, delay: u32 },
    Sched(crate::sm70sched::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::UnknownOpcode { opcode } => write!(f, "opcode {opcode:#05x} is not one that sm70, sm70ops or sm70fp encodes"),
            Error::BranchOffset { index, offset_bytes } => write!(f, "branch at instruction {index} has offset {offset_bytes} bytes, not a multiple of 16"),
            Error::TargetOutside { index, target, len } => write!(f, "branch at instruction {index} jumps to instruction {target}, outside the code of {len} instructions"),
            Error::DelayTooLarge { index, delay } => write!(f, "instruction {index} needs a delay of {delay} cycles, above the largest delay {MAX_DELAY}; a NOP must be placed after it"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
        }
    }
}

/// The registers and predicates one instruction reads and writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Uses {
    pub kind: Kind,
    pub reads: Vec<u8>,
    pub writes: Vec<u8>,
    pub pred_reads: Vec<u8>,
    pub pred_writes: Vec<u8>,
}

/// ShaderModel70::max_instr_delay.
pub const MAX_DELAY: u32 = 15;
/// MIN_INSTR_DELAY (ir.rs).
pub const MIN_DELAY: u8 = 1;
/// ShaderModel70::latency_upper_bound for Ampere and Ada.
pub const LATENCY_UPPER_BOUND: u32 = 30;

/// Decodes by opcode bits 0..12 (ALU: opcode 0..9 plus form 9..12), with the bit ranges of
/// the encoders: dst 16..24, src0 24..32, src1 32..40 (register form), src2 64..72,
/// LDG/STG address 24..32 (pair), STG data 32..40, ISETP dst 81..84, BRA condition 87..90,
/// execution predicate 12..15. RZ (255) and PT (7) are not listed.
pub fn uses(inst: &Inst) -> Result<Uses, Error> {
    // The instructions of `crate::sm70bits` (wide and shared loads and stores, right shift, logic,
    // select) are decoded there; some share an opcode with the ones below, so they are asked first.
    if let Some(u) = crate::sm70bits::uses(inst) {
        return Ok(u);
    }
    // The cycle counter's read (`crate::stagetime`): a fixed-latency write of its destination.
    if crate::stagetime::is_clock(inst) {
        let dst = (inst[0] >> 16 & 0xFF) as u8;
        return Ok(Uses { kind: Kind::Fixed, reads: vec![], writes: vec![dst], pred_reads: vec![], pred_writes: vec![] });
    }
    // The asynchronous copies (`crate::sm80async`).
    if let Some(u) = crate::sm80async::uses(inst) {
        return Ok(u);
    }
    // T6's 64-bit and conversion instructions (`crate::exacttc::uses`).
    if let Some(u) = crate::exacttc::uses(inst) {
        return Ok(u);
    }
    // The block barrier and the atomic add (`crate::sm70sync`).
    if let Some(u) = crate::sm70sync::uses(inst) {
        return Ok(u);
    }
    let op = inst[0] & 0xFFF;
    let kind = crate::sm70fp::kind_of(inst).ok_or(Error::UnknownOpcode { opcode: op })?;
    let dst = (inst[0] >> 16 & 0xFF) as u8;
    let s0 = (inst[0] >> 24 & 0xFF) as u8;
    let s1 = (inst[1] & 0xFF) as u8;
    let s2 = (inst[2] & 0xFF) as u8;
    let (mut r, mut w, mut pw): (Vec<u8>, Vec<u8>, Vec<u8>) = (vec![], vec![], vec![]);
    let mut pr = vec![];
    let ep = (inst[0] >> 12 & 7) as u8;
    if ep != 7 {
        pr.push(ep);
    }
    match op {
        0x802 => w.push(dst),
        0x202 => { r.push(s1); w.push(dst) }
        0x810 | 0x819 => { r.extend([s0, s2]); w.push(dst) }
        0x210 | 0x223 | 0x224 => { r.extend([s0, s1, s2]); w.push(dst) }
        0x221 => { r.extend([s0, s1]); w.push(dst) }
        0x220 => { r.extend([s0, s1, s2]); w.push(dst) }
        0x824 => { r.extend([s0, s2]); w.push(dst) }
        0x919 => w.push(dst),
        0x981 => { r.extend([s0, s0.wrapping_add(1)]); w.push(dst) }
        // A wide store (mem type 73..76: 5 = B64, 6 = B128) reads 2 or 4 data registers.
        0x986 => {
            let words = match inst[2] >> 9 & 7 { 5 => 2u8, 6 => 4, _ => 1 };
            r.extend([s0, s0.wrapping_add(1)]);
            r.extend((0..words).map(|j| s1.wrapping_add(j)));
        }
        0x80c => { r.push(s0); pw.push((inst[2] >> 17 & 7) as u8) }
        0x20c => { r.extend([s0, s1]); pw.push((inst[2] >> 17 & 7) as u8) }
        0x947 => pr.push((inst[2] >> 23 & 7) as u8),
        _ => {}
    }
    r.retain(|&x| x != 255);
    w.retain(|&x| x != 255);
    pr.retain(|&p| p != 7);
    pw.retain(|&p| p != 7);
    Ok(Uses { kind, reads: r, writes: w, pred_reads: pr, pred_writes: pw })
}

/// For each BRA (opcode 0x947), the index it jumps to. set_rel_offset(34..82) holds
/// target - ip - 4 in 32-bit words (signed 48 bits), so the target is index + 1 + offset / 4.
pub fn targets(code: &[Inst]) -> Result<Vec<Option<usize>>, Error> {
    let _ = format!("");
    let _: Option<String> = None;
    code.iter().enumerate().map(|(i, inst)| {
        if inst[0] & 0xFFF != 0x947 {
            return Ok(None);
        }
        let raw = (inst[1] >> 2) as u64 | ((inst[2] & 0x3FFFF) as u64) << 30;
        let v = ((raw << 16) as i64) >> 16;
        if v % 4 != 0 {
            return Err(Error::BranchOffset { index: i, offset_bytes: v * 4 });
        }
        let t = i as i64 + 1 + v / 4;
        if t < 0 || t >= code.len() as i64 {
            return Err(Error::TargetOutside { index: i, target: t, len: code.len() });
        }
        Ok(Some(t as usize))
    }).collect()
}

/// Latency classes of sm80_instr_latencies.rs (RegLatencySM80::op_category) for what VO encodes:
/// MOV, IADD3, SHL (SHF), ISETP: CoupledAlu. IMAD, FFMA, FADD, FMUL: CoupledFMA. NOP: CoupledDisp64.
/// S2R, BRA, EXIT: Decoupled. LDG, STG: DecoupledAgu. Only the Decoupled ones need a scoreboard
/// (SM80Latency::needs_scoreboards); BRA and EXIT are branches and take none.
#[derive(Clone, Copy, PartialEq)]
enum Cat { Alu, Fma, Disp, Dec, Agu }

fn cat(inst: &crate::sm70::Inst, k: Kind) -> Cat {
    match k {
        // 0x25: IMAD.WIDE (exacttc, T6), FMA-class as ptxas times it.
        Kind::Fixed if matches!(inst[0] & 0x1FF, 0x20 | 0x21 | 0x23 | 0x24 | 0x25) => Cat::Fma,
        Kind::Fixed | Kind::Compare => Cat::Alu,
        Kind::Load if inst[0] & 0xFFF == 0x919 => Cat::Dec,
        Kind::Load | Kind::Store => Cat::Agu,
        Kind::Branch | Kind::Exit => Cat::Dec,
        Kind::Nop => Cat::Disp,
    }
}

fn coupled(c: Cat) -> bool { matches!(c, Cat::Alu | Cat::Fma | Cat::Disp) }

/// RegLatencySM80::read_after_write, the rows VO's instructions use.
fn raw(w: Cat, r: Cat) -> u32 {
    if !coupled(w) { return 1; }
    match r {
        Cat::Alu => match w { Cat::Alu => 4, Cat::Fma => 5, _ => 6 },
        Cat::Fma => match w { Cat::Alu => 5, Cat::Fma => 4, _ => 6 },
        Cat::Agu => 5,
        _ => 4,
    }
}
/// RegLatencySM80::write_after_read.
fn war(r: Cat, w: Cat) -> u32 { if !coupled(w) && coupled(r) { 2 } else { 1 } }
/// RegLatencySM80::write_after_write (w1 earlier, w2 later). For a coupled writer before a
/// decoupled one the table gives `pred(has_pred, 1, 5)`; `pred` is in sm75_instr_latencies.rs,
/// not among the sources, so the larger value 5 is taken.
fn waw(w1: Cat, w2: Cat) -> u32 { if !coupled(w2) && coupled(w1) { 5 } else { 1 } }

#[derive(Clone)]
enum Ru { None, Write(usize), Reads(Vec<usize>) }

struct Node { read_dep: Option<usize>, first_wait: Option<usize> }

fn add_waits(nodes: &mut [Node], active: &mut [bool], i: usize, mut w: Vec<usize>) -> Vec<usize> {
    for d in &w { if let Some(r) = nodes[*d].read_dep { active[r] = false; } }
    w.retain(|d| {
        if nodes[*d].first_wait.is_some() || !active[*d] { return false; }
        nodes[*d].first_wait = Some(i);
        active[*d] = false;
        true
    });
    w.sort();
    w.dedup();
    w
}

/// (is_write, instruction, is execution-predicate read, accumulated delay)
type E = (bool, usize, bool, u8);

fn put(v: &mut Vec<E>, e: E) {
    match v.iter_mut().find(|x| (x.0, x.1, x.2) == (e.0, e.1, e.2)) {
        Some(x) => x.3 = x.3.min(e.3),
        None => v.push(e),
    }
    v.sort();
}

/// NAK's non-serial path (calc_instr_deps.rs) over straight code split into blocks.
/// Blocks: one starts at 0, at every BRA target and after every BRA or EXIT. Successors: a BRA's
/// target, and the next block if the BRA (or EXIT) is predicated or conditional, or if the block
/// does not end in a branch.
/// Barriers (assign_barriers): only scoreboarded instructions (S2R, LDG, STG) get a read and a
/// write dependency. A register read by one is waited on by the next instruction that writes it;
/// a register it writes is waited on by the next one that reads or writes it. Branches and EXIT
/// wait on every dependency still open. A dependency is waited on only once (the first time);
/// waiting on a write also covers its read. Then, in code order, each dependency that is waited on
/// later gets a free barrier 0..5 (the lowest); with none free the oldest is freed and the
/// instruction itself waits on it. A barrier is freed when its first waiter waits on it.
/// Delays (calc_delays): a backward pass gives each instruction a start cycle counted from the
/// end of its block: at least the next one's + 1 (exec latency 1 for all of VO's operations), at
/// least 2 after the waiter of any barrier it sets, and at least the later instruction's cycle
/// plus the RAW (writer, reader), WAW and WAR latency of every later use of its registers. An
/// execution-predicate read after a predicate write costs 13 (raw with reader None, as
/// RedirectedFP64); a BRA condition 13, an ISETP 4; predicate WAR and WAW 1. Uses past the end of
/// a block carry the cycles already passed and are dropped once above LATENCY_UPPER_BOUND (30);
/// at a back edge the pass runs again until no block changes (optimistic dataflow), so the loop's
/// head sees the uses of its own body. Delay = own cycle - next one's (0 at the block end), at
/// least MIN_DELAY. A delay above MAX_DELAY is `Error::DelayTooLarge` (NAK would add NOPs).
/// NAK also adds a NOP after instructions with exec latency > 1 (BAR, MEMBAR, CCTL, ...):
/// none of the instructions VO encodes is one, so no builder needs to place such a NOP.
pub fn schedule(code: &[crate::sm70::Inst]) -> Result<Vec<Deps>, Error> {
    schedule_reserving(code, 0)
}

/// `schedule`, with the scoreboards in `reserved` (bit b: scoreboard b) never given to an
/// instruction (LDGDEPBAR counts its copies on scoreboard 0, `crate::sm80async`).
pub fn schedule_reserving(code: &[crate::sm70::Inst], reserved: u8) -> Result<Vec<Deps>, Error> {
    let n = code.len();
    let us: Vec<Uses> = code.iter().map(uses).collect::<Result<_, _>>()?;
    let tg = targets(code)?;
    let ct: Vec<Cat> = (0..n).map(|i| cat(&code[i], us[i].kind)).collect();
    let br = |i: usize| matches!(us[i].kind, Kind::Branch | Kind::Exit);
    let sb = |i: usize| matches!(us[i].kind, Kind::Load | Kind::Store);
    let exec = |i: usize| code[i][0] >> 12 & 7 != 7;
    let srcs = |i: usize| -> Vec<usize> {
        let mut v: Vec<usize> = us[i].reads.iter().map(|&r| r as usize).collect();
        v.extend(us[i].pred_reads.iter().skip(exec(i) as usize).map(|&p| 256 + p as usize));
        v
    };
    let dsts = |i: usize| -> Vec<usize> {
        let mut v: Vec<usize> = us[i].writes.iter().map(|&r| r as usize).collect();
        v.extend(us[i].pred_writes.iter().map(|&p| 256 + p as usize));
        v
    };
    // Pass 1: dependencies and their first waits.
    let mut ru = vec![Ru::None; 264];
    let (mut nodes, mut active, mut ideps, mut waits) = (Vec::new(), Vec::new(), vec![None; n], Vec::new());
    for i in 0..n {
        let mut w = Vec::new();
        if br(i) {
            w = (0..active.len()).filter(|&d| active[d]).collect();
        } else {
            let take = |u: &mut Ru, w: &mut Vec<usize>| if let Ru::Write(x) = *u { w.push(x); *u = Ru::None; };
            if exec(i) { take(&mut ru[256 + us[i].pred_reads[0] as usize], &mut w); }
            if sb(i) {
                let (rd, wr) = (nodes.len(), nodes.len() + 1);
                nodes.push(Node { read_dep: None, first_wait: None });
                nodes.push(Node { read_dep: Some(rd), first_wait: None });
                active.extend([false, false]);
                ideps[i] = Some((rd, wr));
                for s in srcs(i) {
                    active[rd] = true;
                    match &mut ru[s] {
                        Ru::Reads(v) => v.push(rd),
                        u => { if let Ru::Write(x) = *u { w.push(x); } *u = Ru::Reads(vec![rd]); }
                    }
                }
                for d in dsts(i) {
                    active[wr] = true;
                    let old = core::mem::replace(&mut ru[d], Ru::Write(wr));
                    match old { Ru::Write(x) => w.push(x), Ru::Reads(v) => w.extend(v.into_iter().filter(|&x| x != rd)), Ru::None => {} }
                }
            } else {
                for s in srcs(i) { take(&mut ru[s], &mut w); }
                for d in dsts(i) {
                    match core::mem::replace(&mut ru[d], Ru::None) { Ru::Write(x) => w.push(x), Ru::Reads(v) => w.extend(v), Ru::None => {} }
                }
            }
        }
        waits.push(add_waits(&mut nodes, &mut active, i, w));
    }
    // Pass 2: barrier numbers.
    let mut deps = vec![Deps { delay: 0, yld: false, wr_bar: None, rd_bar: None, wait_mask: 0, reuse_mask: 0 }; n];
    let mut bars = [usize::MAX; 6];
    const HELD: usize = usize::MAX - 1;
    for (b, x) in bars.iter_mut().enumerate() {
        if reserved >> b & 1 == 1 { *x = HELD; }
    }
    for i in 0..n {
        let mut mask = 0u8;
        for d in &waits[i] {
            if let Some(b) = bars.iter().position(|x| x == d) { mask |= 1 << b; bars[b] = usize::MAX; }
        }
        if let Some((rd, wr)) = ideps[i] {
            for (dep, is_rd) in [(rd, true), (wr, false)] {
                if !nodes[dep].first_wait.map_or(false, |f| f > i) { continue; }
                let b = bars.iter().position(|&x| x == usize::MAX).unwrap_or_else(|| {
                    let b = (0..6).filter(|&b| bars[b] != HELD).min_by_key(|&b| bars[b]).unwrap();
                    mask |= 1 << b;
                    b
                });
                bars[b] = dep;
                if is_rd { deps[i].rd_bar = Some(b as u8) } else { deps[i].wr_bar = Some(b as u8) }
            }
        }
        deps[i].wait_mask = mask;
    }
    // Blocks and successors.
    let mut start = vec![false; n + 1];
    start[0] = true;
    for i in 0..n {
        if br(i) { start[i + 1] = true; }
        if let Some(t) = tg[i] { start[t] = true; }
    }
    let heads: Vec<usize> = (0..n).filter(|&i| start[i]).collect();
    let mut block_of = vec![0; n];
    for i in 0..n { block_of[i] = heads.iter().rposition(|&h| h <= i).unwrap(); }
    let nb = heads.len();
    let end = |b: usize| if b + 1 < nb { heads[b + 1] } else { n };
    let succ: Vec<Vec<usize>> = (0..nb).map(|b| {
        let l = end(b) - 1;
        let mut s = Vec::new();
        if let Some(t) = tg[l] { s.push(block_of[t]); }
        let fall = match us[l].kind { Kind::Branch | Kind::Exit => !us[l].pred_reads.is_empty(), _ => true };
        if fall && b + 1 < nb { s.push(b + 1); }
        s
    }).collect();
    // Pass 3: delays by backward dataflow to a fixed point.
    let mut st_in: Vec<Vec<Vec<E>>> = vec![vec![Vec::new(); 264]; nb];
    let mut cyc = vec![0u32; n];
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            let mut u: Vec<Vec<E>> = vec![Vec::new(); 264];
            for &s in &succ[b] { for r in 0..264 { for &e in &st_in[s][r] { put(&mut u[r], e); } } }
            let (mut cur, mut bc) = (0u32, [0u32; 6]);
            for i in (heads[b]..end(b)).rev() {
                let mut ms = cur + 1;
                for bar in [deps[i].rd_bar, deps[i].wr_bar].into_iter().flatten() { ms = ms.max(bc[bar as usize] + 2); }
                let at = |o: usize, d: u8, l: u32, cyc: &[u32]| if block_of[o] == b && o > i { cyc[o] + l } else { l.saturating_sub(d as u32) };
                for d in dsts(i) {
                    for &(w, o, paw, dl) in &u[d] {
                        let l = if d >= 256 { if w { 1 } else if !paw && ct[o] == Cat::Alu { 4 } else { 13 } }
                            else if w { waw(ct[i], ct[o]) } else { raw(ct[i], ct[o]) };
                        ms = ms.max(at(o, dl, l, &cyc));
                    }
                    u[d] = vec![(true, i, false, 0)];
                }
                if exec(i) { put(&mut u[256 + us[i].pred_reads[0] as usize], (false, i, true, 0)); }
                for s in srcs(i) {
                    for &(w, o, _, dl) in &u[s] {
                        if w { ms = ms.max(at(o, dl, if s >= 256 { 1 } else { war(ct[i], ct[o]) }, &cyc)); }
                    }
                    put(&mut u[s], (false, i, false, 0));
                }
                cyc[i] = ms;
                for (bar, c) in bc.iter_mut().enumerate() { if deps[i].wait_mask >> bar & 1 == 1 { *c = ms; } }
                cur = ms;
            }
            for v in u.iter_mut() {
                v.retain_mut(|e| {
                    let over = if block_of[e.1] == b { cyc[e.1] } else { 0 };
                    let ex = cur.saturating_sub(over).min(255) as u8;
                    match e.3.checked_add(ex) { Some(a) if (a as u32) <= LATENCY_UPPER_BOUND => { e.3 = a; true } _ => false }
                });
            }
            if u != st_in[b] { st_in[b] = u; changed = true; }
        }
        if !changed { break; }
    }
    for i in 0..n {
        let next = if i + 1 < n && block_of[i + 1] == block_of[i] { cyc[i + 1] } else { 0 };
        let d = cyc[i] - next;
        if d > MAX_DELAY { return Err(Error::DelayTooLarge { index: i, delay: d }); }
        deps[i].delay = (d as u8).max(MIN_DELAY);
    }
    Ok(deps)
}

// Section 3: apply and describe. Fully qualified paths only, so no `use` line clashes.

/// Runs `schedule` on the whole kernel, then writes each Deps into its instruction's
/// word 3 with `crate::sm70sched::apply`. All other bits stay as they are.
pub fn apply(code: &mut [crate::sm70::Inst]) -> Result<(), Error> {
    apply_reserving(code, 0)
}

/// `apply` with `schedule_reserving`.
pub fn apply_reserving(code: &mut [crate::sm70::Inst], reserved: u8) -> Result<(), Error> {
    let deps = schedule_reserving(code, reserved)?;
    for (inst, d) in code.iter_mut().zip(deps.iter()) {
        crate::sm70sched::apply(inst, d).map_err(Error::Sched)?;
    }
    Ok(())
}

/// One line for each instruction:
/// `"{:04x}: {name} reads R1 R2 writes R4 preds P0 -> P0 | {sched}"`.
/// - The address is the byte offset (index * 16).
/// - The name comes from `crate::sm70fp::describe` (the text after its hex words).
/// - The registers and predicates come from `uses`.
/// - The last part is `crate::sm70sched::describe` of the word 3 as given (call `apply` first
///   to see the timed schedule).
pub fn describe(code: &[crate::sm70::Inst]) -> Result<alloc::vec::Vec<alloc::string::String>, Error> {
    let regs = |v: &[u8], p: char| -> alloc::string::String {
        let parts: alloc::vec::Vec<alloc::string::String> = v.iter().map(|r| alloc::format!("{p}{r}")).collect();
        parts.join(" ")
    };
    code.iter()
        .enumerate()
        .map(|(n, inst)| {
            let u = uses(inst)?;
            let full = crate::sm70fp::describe(inst);
            let name = full.split("  ").nth(1).unwrap_or("unknown");
            Ok(alloc::format!(
                "{:04x}: {} reads {} writes {} preds {} -> {} | {}",
                n * 16, name, regs(&u.reads, 'R'), regs(&u.writes, 'R'),
                regs(&u.pred_reads, 'P'), regs(&u.pred_writes, 'P'),
                crate::sm70sched::describe(inst[3])
            ))
        })
        .collect()
}
