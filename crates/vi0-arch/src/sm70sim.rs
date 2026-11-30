//! A host interpreter of VO's SM70+ kernels: it runs the instructions exactly as the encoders of
//! `crate::sm70`, `crate::sm70ops`, `crate::sm70fp` and `crate::sm70bits` place their fields, so a
//! kernel can be checked against the processor before it goes to the card. Timing is ignored.

use alloc::vec::Vec;
use core::fmt;

/// What went wrong while running a kernel.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Unmapped { address: u64 },
    Unaligned { address: u64 },
    SharedOutside { offset: i64, shared_bytes: u32 },
    Limit { limit: u64 },
    Unknown { index: usize, opcode: u32 },
    OffEnd { index: usize },
    Code { words: usize },
    Branch { index: usize },
    /// Every live thread waits at a barrier that will never be full.
    Deadlock { waiting: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unmapped { address } => write!(f, "load of address {address:#x}, which was never filled, stored or covered by a rule (a fault on the card)"),
            Error::Unaligned { address } => write!(f, "global address {address:#x} is not a multiple of 4 bytes"),
            Error::SharedOutside { offset, shared_bytes } => write!(f, "shared access at offset {offset} is outside the block's {shared_bytes} bytes of shared memory"),
            Error::Limit { limit } => write!(f, "the block ran more than {limit} instructions: a loop that never ends?"),
            Error::Unknown { index, opcode } => write!(f, "instruction {index} has opcode {opcode:#05x}, an opcode or form this interpreter does not know"),
            Error::OffEnd { index } => write!(f, "a thread ran off the end of the code at instruction {index}"),
            Error::Code { words } => write!(f, "{words} words is not a whole number of instructions (4 words each)"),
            Error::Branch { index } => write!(f, "the branch at instruction {index} has a bad offset or a target outside the code"),
            Error::Deadlock { waiting } => write!(f, "{waiting} threads wait at barriers that will never be full: a deadlock (a hang on the card)"),
        }
    }
}

/// Global memory: one 32-bit word at a 64-bit address that is a multiple of 4.
pub trait Memory {
    fn load(&mut self, address: u64) -> Result<u32, Error>;
    fn store(&mut self, address: u64, word: u32) -> Result<(), Error>;
}

/// Memory that holds only the words written to it, plus ranges given by rules.
pub struct Sparse {
    words: alloc::collections::BTreeMap<u64, u32>,
    rules: Vec<(u64, u64, alloc::boxed::Box<dyn Fn(u64) -> u32>)>,
}

impl Sparse {
    /// Empty memory: every load is `Unmapped` until filled, stored or covered by a rule.
    pub fn new() -> Sparse {
        Sparse { words: alloc::collections::BTreeMap::new(), rules: Vec::new() }
    }

    /// Writes `words` from `address` on, 4 bytes apart.
    pub fn fill(&mut self, address: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.words.insert(address + 4 * i as u64, w);
        }
    }

    /// The word at `address`: a stored word first, else the latest rule covering it.
    pub fn word(&self, address: u64) -> Option<u32> {
        if let Some(&w) = self.words.get(&address) {
            return Some(w);
        }
        self.rules
            .iter()
            .rev()
            .find(|(first, bytes, _)| address >= *first && address - *first < *bytes)
            .map(|(first, _, f)| f((address - first) / 4))
    }

    /// `bytes` from `first` read as f((address - first) / 4) until stored to.
    pub fn rule(&mut self, first: u64, bytes: u64, f: alloc::boxed::Box<dyn Fn(u64) -> u32>) {
        self.rules.push((first, bytes, f));
    }
}

impl Memory for Sparse {
    fn load(&mut self, address: u64) -> Result<u32, Error> {
        if address % 4 != 0 {
            return Err(Error::Unaligned { address });
        }
        self.word(address).ok_or(Error::Unmapped { address })
    }

    fn store(&mut self, address: u64, word: u32) -> Result<(), Error> {
        if address % 4 != 0 {
            return Err(Error::Unaligned { address });
        }
        self.words.insert(address, word);
        Ok(())
    }
}

/// What a run did.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Stats {
    pub instructions: u64,
    pub multiply_adds: u64,
    pub global_loads: u64,
    pub global_stores: u64,
    pub shared_loads: u64,
    pub shared_stores: u64,
    pub barriers: u64,
}

/// One thread: registers (R255 reads 0), predicates (P7 true), program counter, and
/// state 0 running, 1 at a barrier, 2 exited.
struct Thread {
    regs: [u32; 256], preds: [bool; 8], pc: usize, state: u8, index: u32,
    /// The barrier this thread waits at (state 1).
    wait_id: u8,
    /// Asynchronous copies (LDGSTS) asked since the last LDGDEPBAR: (shared word, value).
    open: Vec<(usize, u32)>,
    /// Closed groups not yet written to shared memory, oldest first.
    groups: alloc::collections::VecDeque<Vec<(usize, u32)>>,
}

/// How a block is run (`run_block_with`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Options {
    /// Asynchronous copies land in shared memory as soon as they are asked (the earliest the card
    /// may write them); otherwise when a DEPBAR waits for their group (the latest). A kernel must
    /// be right both ways.
    pub early_copies: bool,
    /// The threads are run from the last to the first (a barrier's waiters are released in another
    /// order); otherwise from the first.
    pub reverse: bool,
    /// Some(n): each thread runs at most n instructions before the next one gets its turn (for
    /// kernels whose threads wait by reading shared memory in a loop, as an mbarrier's waiters).
    pub quantum: Option<u32>,
}

/// Barriers 0..16: arrivals so far, the live threads (count 0 means all of them), and the one a
/// step has just filled.
struct Bars { arrivals: [u32; 16], live: u32, done: Option<u8>, whole: [bool; 16] }

/// One shared-memory access of one thread (`run_block_traced`): the instruction's index, the
/// thread's index in its block, the byte offset, the words (1, 2 or 4), and whether it stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedAccess { pub pc: u32, pub thread: u32, pub byte: u32, pub words: u8, pub store: bool }

/// Four words an instruction.
pub fn words_to_code(words: &[u32]) -> Result<Vec<crate::sm70::Inst>, Error> {
    if words.len() % 4 != 0 {
        return Err(Error::Code { words: words.len() });
    }
    Ok(words.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
}

/// The signed 24-bit byte offset at bits 40..64 (word 1, bits 8..32).
fn s2_off(inst: &crate::sm70::Inst) -> i64 {
    ((inst[1] as i32) >> 8) as i64
}

/// F16 bits (low half) to f32.
fn s2_h2f(h: u32) -> f32 {
    let (s, e, m) = (h >> 15 & 1, h >> 10 & 0x1F, h & 0x3FF);
    let v = if e == 0 {
        m as f32 * (1.0 / 16_777_216.0)
    } else if e == 31 {
        if m == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits((e + 112) << 23 | m << 13)
    };
    if s == 1 { -v } else { v }
}

/// f32 to F16 bits, round to nearest even.
fn s2_f2h(x: f32) -> u32 {
    let b = x.to_bits();
    let s = (b >> 16) & 0x8000;
    let ex = (b >> 23 & 0xFF) as i32;
    if ex == 0xFF { return s | 0x7C00 | if b & 0x7F_FFFF != 0 { 0x200 } else { 0 }; }
    let e = ex - 127 + 15;
    if e >= 31 { return s | 0x7C00; }
    let round = |h: u32, rem: u32, half: u32| if rem > half || (rem == half && h & 1 == 1) { h + 1 } else { h };
    if e <= 0 {
        if e < -10 { return s; }
        let m = (b & 0x7F_FFFF) | 0x80_0000;
        let sh = (14 - e) as u32;
        return s | round(m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1));
    }
    let m = b & 0x7F_FFFF;
    s | round((e as u32) << 10 | m >> 13, m & 0x1FFF, 0x1000)
}

/// Opcodes (bits 0..12) this interpreter runs.
const KNOWN: [u32; 35] = [
    0x802, 0x202, 0x810, 0x210, 0x819, 0x223, 0x221, 0x220, 0x224, 0x824, 0x919, 0x981, 0x986,
    0x9a8, 0x80c, 0x20c, 0x947, 0x94D, 0x918, 0xB1D, 0x812, 0x212, 0x207, 0x306, 0x304, 0x984,
    0x988, 0x219, 0x805, 0xfae, 0x9af, 0x91a, 0xf8c, 0x9b0, 0x882,
];

/// Runs the one instruction at `t.pc` (see the module conventions).
#[allow(clippy::too_many_arguments)]
fn step(code: &[crate::sm70::Inst], targets: &[Option<usize>], t: &mut Thread, ids: [u32; 4], shared: &mut [u32], memory: &mut dyn Memory, fma: &dyn Fn(f32, f32, f32) -> f32, stats: &mut Stats, trace: &mut Option<alloc::vec::Vec<SharedAccess>>, bars: &mut Bars, opts: Options) -> Result<(), Error> {
    let pc = t.pc;
    let inst = *code.get(pc).ok_or(Error::OffEnd { index: pc })?;
    let op = inst[0] & 0xFFF;
    if !KNOWN.contains(&op) {
        return Err(Error::Unknown { index: pc, opcode: op });
    }
    stats.instructions += 1;
    t.regs[255] = 0;
    t.preds[7] = true;
    let ep = (inst[0] >> 12 & 7) as usize;
    if t.preds[ep] == (inst[0] >> 15 & 1 == 1) {
        t.pc += 1;
        return Ok(());
    }
    let dst = (inst[0] >> 16 & 0xFF) as usize;
    let s0 = (inst[0] >> 24 & 0xFF) as usize;
    let s1 = (inst[1] & 0xFF) as usize;
    let s2 = (inst[2] & 0xFF) as usize;
    let r = |t: &Thread, x: usize| if x == 255 { 0 } else { t.regs[x] };
    let (a, b, c) = (r(t, s0), r(t, s1), r(t, s2));
    let f = f32::from_bits;
    let pair = |t: &Thread, x: usize| (r(t, x) as u64 | (r(t, (x + 1) & 0xFF) as u64) << 32).wrapping_add(s2_off(&inst) as u64);
    let cond = |t: &Thread| t.preds[(inst[2] >> 23 & 7) as usize] != (inst[2] >> 26 & 1 == 1);
    let shared_bytes = shared.len() as u32 * 4;
    let sidx = |base: u32| -> Result<usize, Error> {
        let off = base as i64 + s2_off(&inst);
        if off < 0 || off % 4 != 0 || off + 4 > shared_bytes as i64 {
            return Err(Error::SharedOutside { offset: off, shared_bytes });
        }
        Ok((off / 4) as usize)
    };
    let mut next = pc + 1;
    let mut out: Option<u32> = None;
    match op {
        0x802 => out = Some(inst[1]),
        0x202 => out = Some(b),
        0x810 => out = Some(a.wrapping_add(inst[1]).wrapping_add(c)),
        0x210 => out = Some(a.wrapping_add(b).wrapping_add(c)),
        0x819 | 0x219 => {
            // OpShf (sm70_encode.rs): low = src0, the shift an immediate (0x819) or a register
            // (0x219), high = src2; data type 73..75 (0 I64, 1 U64, 2 I32, 3 U32), wrap 75,
            // right 76, dst_high 80. A 64-bit shift works on high:low and gives one half.
            let amount = if op == 0x819 { inst[1] } else { b };
            let dt = inst[2] >> 9 & 3;
            let (wide, signed) = (dt < 2, dt % 2 == 0);
            let (wrap, right, high_half) = (inst[2] >> 11 & 1 == 1, inst[2] >> 12 & 1 == 1, inst[2] >> 16 & 1 == 1);
            let bits = if wide { 64 } else { 32 };
            let sh = if wrap { amount & (bits - 1) } else { amount };
            let v: u64 = if wide { (c as u64) << 32 | a as u64 } else { a as u64 };
            let r: u64 = if sh >= bits {
                if right && signed && (v >> (bits - 1)) & 1 == 1 { u64::MAX } else { 0 }
            } else if right {
                if signed {
                    if wide { ((v as i64) >> sh) as u64 } else { ((v as u32 as i32) >> sh) as u32 as u64 }
                } else { v >> sh }
            } else { v << sh };
            out = Some(if wide && high_half { (r >> 32) as u32 } else { r as u32 });
        }
        0x223 => { stats.multiply_adds += 1; out = Some(fma(f(a), f(b), f(c)).to_bits()) }
        0x221 => out = Some((f(a) + f(b)).to_bits()),
        0x220 => out = Some((f(a) * f(b)).to_bits()),
        0x224 => { stats.multiply_adds += 1; out = Some(a.wrapping_mul(b).wrapping_add(c)) }
        0x824 => { stats.multiply_adds += 1; out = Some(a.wrapping_mul(inst[1]).wrapping_add(c)) }
        0x919 => {
            let sv = (inst[2] >> 8 & 0xFF) as u8;
            out = Some(match sv {
                x if x == crate::sm70ops::SV_TID_X => ids[0],
                x if x == crate::sm70fp::SV_TID_Y => ids[1],
                x if x == crate::sm70ops::SV_CTAID_X => ids[2],
                x if x == crate::sm70fp::SV_CTAID_Y => ids[3],
                _ => return Err(Error::Unknown { index: pc, opcode: op }),
            });
        }
        0x981 => {
            let n = match inst[2] >> 9 & 7 { 4 => 1, 5 => 2, 6 => 4, _ => return Err(Error::Unknown { index: pc, opcode: op }) };
            let ad = pair(t, s0);
            // The card raised "Misaligned Address" (run 39) for a 64-bit load at an address that
            // was not a multiple of 8: a load of n words needs a multiple of 4 * n bytes.
            if ad % (4 * n as u64) != 0 {
                return Err(Error::Unaligned { address: ad });
            }
            // And its registers must start at a multiple of n: the card raised "Misaligned Register"
            // (run 49) for a 128-bit shared load into R30.
            if dst % n != 0 {
                return Err(Error::Unknown { index: pc, opcode: op });
            }
            for i in 0..n {
                let w = memory.load(ad.wrapping_add(4 * i as u64))?;
                stats.global_loads += 1;
                if dst + i < 255 { t.regs[dst + i] = w; }
            }
        }
        0x986 => {
            // Mem type 73..76 as for 0x981: 4 = B32, 6 = B128 (ptxas 12.4, sm_89:
            // `STG.E.128 [R2.64+0x10], R8` = 0x0000100802007986 / 0x000fe2000c101d04, B32 ...1904).
            let n = match inst[2] >> 9 & 7 { 4 => 1, 5 => 2, 6 => 4, _ => return Err(Error::Unknown { index: pc, opcode: op }) };
            let ad = pair(t, s0);
            let src = (inst[1] & 0xFF) as usize;
            if ad % (4 * n as u64) != 0 {
                return Err(Error::Unaligned { address: ad });
            }
            if n > 1 && src % n != 0 {
                return Err(Error::Unknown { index: pc, opcode: op });
            }
            for i in 0..n {
                let w = if n == 1 { b } else if src + i < 255 { t.regs[src + i] } else { 0 };
                memory.store(ad.wrapping_add(4 * i as u64), w)?;
                stats.global_stores += 1;
            }
        }
        0x9a8 => {
            let ad = pair(t, s0);
            let old = memory.load(ad)?;
            // Atom op 87..91: 0 add, 3 inc (old >= b ? 0 : old + 1).
            let new = match inst[2] >> 23 & 0xF {
                0 => old.wrapping_add(b),
                3 => if old >= b { 0 } else { old + 1 },
                _ => return Err(Error::Unknown { index: pc, opcode: op }),
            };
            memory.store(ad, new)?;
            stats.global_loads += 1;
            stats.global_stores += 1;
            out = Some(old);
        }
        0x80c | 0x20c => {
            let y = if op == 0x80c { inst[1] } else { b };
            let o = if inst[2] >> 9 & 1 == 1 { (a as i32).cmp(&(y as i32)) } else { a.cmp(&y) };
            use core::cmp::Ordering::*;
            let v = match inst[2] >> 12 & 7 {
                1 => o == Less, 2 => o == Equal, 3 => o != Greater,
                4 => o == Greater, 5 => o != Equal, 6 => o != Less,
                _ => return Err(Error::Unknown { index: pc, opcode: op }),
            };
            let pd = (inst[2] >> 17 & 7) as usize;
            if pd != 7 { t.preds[pd] = v; }
        }
        0x947 => {
            if cond(t) { next = targets.get(pc).copied().flatten().ok_or(Error::Branch { index: pc })?; }
        }
        0x94D => t.state = 2,
        // The cycle counter's low word: here, the instructions run so far (it only ever rises).
        0x805 => out = Some(stats.instructions as u32),
        0x918 => {}
        0xB1D => {
            // Barrier id, count (0: every live thread), arrive only (BAR.ARV) or wait (BAR.SYNC).
            let (id, count, arv) = crate::sm80async::bar_of(&inst);
            let want = if count == 0 { bars.live } else { count };
            bars.arrivals[id as usize] += 1;
            bars.whole[id as usize] = count == 0;
            if !arv {
                t.state = 1;
                t.wait_id = id;
            }
            // A whole-block barrier (count 0) is released after the pass, as before named barriers
            // (so every thread reaches it in thread order); a counted one at once.
            if count != 0 && bars.arrivals[id as usize] >= want {
                bars.arrivals[id as usize] = 0;
                bars.done = Some(id);
            }
            stats.barriers += 1;
        }
        0xfae => {
            // LDGSTS.128: 16 bytes from [global pair + bits 32..44] to [shared + bits 44..64].
            let gad = (r(t, s0) as u64 | (r(t, (s0 + 1) & 0xFF) as u64) << 32).wrapping_add((inst[1] & 0xFFF) as u64);
            let sad = r(t, dst) as i64 + (inst[1] >> 12) as i64;
            if gad % 16 != 0 {
                return Err(Error::Unaligned { address: gad });
            }
            if sad < 0 || sad % 16 != 0 || sad + 16 > shared_bytes as i64 {
                return Err(Error::SharedOutside { offset: sad, shared_bytes });
            }
            for k in 0..4 {
                let w = memory.load(gad + 4 * k as u64)?;
                stats.global_loads += 1;
                let at = (sad / 4) as usize + k;
                if opts.early_copies { shared[at] = w; } else { t.open.push((at, w)); }
            }
        }
        // UMOV: uniform registers only hold L2 cache policies here, which do not change data.
        0x882 => {}
        0x9af => {
            let g = core::mem::take(&mut t.open);
            t.groups.push_back(g);
        }
        0xf8c | 0x9b0 => {
            // An mbarrier arrive (ATOMS.ARRIVE.64), or one once this thread's copies have landed
            // (ARRIVES.LDGSTSBAR.64: they are written now, the latest they may land).
            if op == 0x9b0 {
                for (at, w) in core::mem::take(&mut t.open) {
                    shared[at] = w;
                }
                while let Some(g) = t.groups.pop_front() {
                    for (at, w) in g {
                        shared[at] = w;
                    }
                }
            }
            let i = sidx(a)?;
            if i % 2 != 0 || (i + 2) * 4 > shared_bytes as usize {
                return Err(Error::SharedOutside { offset: (i * 4) as i64, shared_bytes });
            }
            let (lo, hi) = (shared[i], shared[i + 1]);
            let (nlo, nhi) = crate::sm80async::mbar_arrive(lo, hi);
            shared[i] = nlo;
            shared[i + 1] = nhi;
            if op == 0xf8c && dst != 255 {
                t.regs[dst] = lo;
                t.regs[dst + 1] = hi;
            }
        }
        0x91a => {
            let keep = (inst[1] >> 6 & 0x3F) as usize;
            while t.groups.len() > keep {
                for (at, w) in t.groups.pop_front().unwrap_or_default() {
                    shared[at] = w;
                }
            }
        }
        0x812 | 0x212 => {
            let y = if op == 0x812 { inst[1] } else { b };
            let lut = inst[2] >> 8 & 0xFF;
            let mut v = 0u32;
            for i in 0..8 {
                if lut >> i & 1 == 1 {
                    v |= (if i & 4 != 0 { a } else { !a }) & (if i & 2 != 0 { y } else { !y }) & (if i & 1 != 0 { c } else { !c });
                }
            }
            out = Some(v);
        }
        0x207 => out = Some(if cond(t) { a } else { b }),
        0x306 => out = Some(if inst[2] >> 10 & 1 == 1 { b as i32 as f32 } else { b as f32 }.to_bits()),
        0x304 => out = Some(if inst[2] >> 11 & 3 == 2 { s2_h2f(b & 0xFFFF).to_bits() } else { s2_f2h(f(b)) }),
        0x984 => {
            // 1, 2 or 4 words into registers in a row; the address a multiple of the load's size.
            let n: usize = match inst[2] >> 9 & 7 { 5 => 2, 6 => 4, _ => 1 };
            let i = sidx(a)?;
            if (i * 4) % (4 * n) != 0 || (i + n) * 4 > shared_bytes as usize {
                return Err(Error::SharedOutside { offset: (i * 4) as i64, shared_bytes });
            }
            // The registers of a load of n words start at a multiple of n ("Misaligned Register", run 49).
            if dst % n != 0 {
                return Err(Error::Unknown { index: pc, opcode: op });
            }
            stats.shared_loads += 1;
            if let Some(tr) = trace.as_mut() {
                tr.push(SharedAccess { pc: pc as u32, thread: t.index, byte: (i * 4) as u32, words: n as u8, store: false });
            }
            for k in 0..n {
                if dst + k < 255 { t.regs[dst + k] = shared[i + k]; }
            }
        }
        0x988 => {
            // 1, 2 or 4 words from registers in a row; the same alignment rules as the loads.
            let n: usize = match inst[2] >> 9 & 7 { 5 => 2, 6 => 4, _ => 1 };
            let i = sidx(a)?;
            if (i * 4) % (4 * n) != 0 || (i + n) * 4 > shared_bytes as usize {
                return Err(Error::SharedOutside { offset: (i * 4) as i64, shared_bytes });
            }
            let v = (inst[1] & 0xFF) as usize;
            if n > 1 && (v % n != 0 || v + n > 255) {
                return Err(Error::Unknown { index: pc, opcode: op });
            }
            stats.shared_stores += 1;
            if let Some(tr) = trace.as_mut() {
                tr.push(SharedAccess { pc: pc as u32, thread: t.index, byte: (i * 4) as u32, words: n as u8, store: true });
            }
            if n == 1 {
                shared[i] = b
            } else {
                for k in 0..n {
                    shared[i + k] = t.regs[v + k];
                }
            }
        }
        _ => return Err(Error::Unknown { index: pc, opcode: op }),
    }
    if let Some(v) = out {
        if dst != 255 { t.regs[dst] = v; }
    }
    t.pc = next;
    Ok(())
}

/// Runs every thread of one block, in order of thread index, each until a barrier or EXIT;
/// when all live threads stand at a barrier they all pass it. More than `limit` instructions
/// is `Error::Limit`.
pub fn run_block(code: &[crate::sm70::Inst], grid: [u32; 3], block: [u32; 3], block_index: [u32; 3], shared_bytes: u32, memory: &mut dyn Memory, fma: &dyn Fn(f32, f32, f32) -> f32, limit: u64) -> Result<Stats, Error> {
    run_block_inner(code, grid, block, block_index, shared_bytes, memory, fma, limit, &mut None, Options::default())
}

/// `run_block` with `Options`.
#[allow(clippy::too_many_arguments)]
pub fn run_block_with(code: &[crate::sm70::Inst], grid: [u32; 3], block: [u32; 3], block_index: [u32; 3], shared_bytes: u32, memory: &mut dyn Memory, fma: &dyn Fn(f32, f32, f32) -> f32, limit: u64, opts: Options) -> Result<Stats, Error> {
    run_block_inner(code, grid, block, block_index, shared_bytes, memory, fma, limit, &mut None, opts)
}

/// `run_block`, and every shared-memory access of every thread, in the order each thread made them.
pub fn run_block_traced(code: &[crate::sm70::Inst], grid: [u32; 3], block: [u32; 3], block_index: [u32; 3], shared_bytes: u32, memory: &mut dyn Memory, fma: &dyn Fn(f32, f32, f32) -> f32, limit: u64) -> Result<(Stats, alloc::vec::Vec<SharedAccess>), Error> {
    let mut trace = Some(alloc::vec::Vec::new());
    let stats = run_block_inner(code, grid, block, block_index, shared_bytes, memory, fma, limit, &mut trace, Options::default())?;
    Ok((stats, trace.unwrap_or_default()))
}

#[allow(clippy::too_many_arguments)]
fn run_block_inner(code: &[crate::sm70::Inst], grid: [u32; 3], block: [u32; 3], block_index: [u32; 3], shared_bytes: u32, memory: &mut dyn Memory, fma: &dyn Fn(f32, f32, f32) -> f32, limit: u64, trace: &mut Option<alloc::vec::Vec<SharedAccess>>, opts: Options) -> Result<Stats, Error> {
    let _ = grid;
    let targets = crate::sm70timed::targets(code).map_err(|e| match e {
        crate::sm70timed::Error::BranchOffset { index, .. } | crate::sm70timed::Error::TargetOutside { index, .. } => Error::Branch { index },
        _ => Error::Branch { index: 0 },
    })?;
    let n = block[0] as usize * block[1] as usize * block[2] as usize;
    let mut shared = alloc::vec![0xDEAD_BEEFu32; (shared_bytes / 4) as usize];
    let mut stats = Stats::default();
    let mut preds = [false; 8];
    preds[7] = true;
    let mut threads: alloc::vec::Vec<Thread> = (0..n).map(|i| Thread { regs: [0; 256], preds, pc: 0, state: 0, index: i as u32, wait_id: 0, open: Vec::new(), groups: Default::default() }).collect();
    let mut bars = Bars { arrivals: [0; 16], live: n as u32, done: None, whole: [false; 16] };
    let order: Vec<usize> = if opts.reverse { (0..n).rev().collect() } else { (0..n).collect() };
    loop {
        let mut ran = false;
        for &i in &order {
            let ids = [i as u32 % block[0], (i as u32 / block[0]) % block[1], block_index[0], block_index[1]];
            let mut turn = 0u32;
            while threads[i].state == 0 && opts.quantum.map_or(true, |q| turn < q) {
                turn += 1;
                ran = true;
                step(code, &targets, &mut threads[i], ids, &mut shared, memory, fma, &mut stats, trace, &mut bars, opts)?;
                if threads[i].state == 2 {
                    bars.live -= 1;
                }
                if let Some(id) = bars.done.take() {
                    for t in threads.iter_mut().filter(|t| t.state == 1 && t.wait_id == id) {
                        t.state = 0;
                    }
                }
                if stats.instructions > limit {
                    return Err(Error::Limit { limit });
                }
            }
        }
        if threads.iter().all(|t| t.state == 2) {
            return Ok(stats);
        }
        // A whole-block barrier (count 0) is full once every live thread waits at it (threads
        // that exited no longer count).
        for id in 0..16u8 {
            let waiting = threads.iter().filter(|t| t.state == 1 && t.wait_id == id).count() as u32;
            if bars.whole[id as usize] && waiting > 0 && waiting == bars.live {
                bars.arrivals[id as usize] = 0;
                for t in threads.iter_mut().filter(|t| t.state == 1 && t.wait_id == id) {
                    t.state = 0;
                }
                ran = true;
            }
        }
        if !ran {
            return Err(Error::Deadlock { waiting: threads.iter().filter(|t| t.state == 1).count() });
        }
    }
}

/// Every block of the grid, one after another (x fastest), the Stats summed.
pub fn run_grid(code: &[crate::sm70::Inst], grid: [u32; 3], block: [u32; 3], shared_bytes: u32, memory: &mut dyn Memory, fma: &dyn Fn(f32, f32, f32) -> f32, limit: u64) -> Result<Stats, Error> {
    let mut total = Stats::default();
    for z in 0..grid[2] {
        for y in 0..grid[1] {
            for x in 0..grid[0] {
                let s = run_block(code, grid, block, [x, y, z], shared_bytes, memory, fma, limit)?;
                total.instructions += s.instructions;
                total.multiply_adds += s.multiply_adds;
                total.global_loads += s.global_loads;
                total.global_stores += s.global_stores;
                total.shared_loads += s.shared_loads;
                total.shared_stores += s.shared_stores;
                total.barriers += s.barriers;
            }
        }
    }
    Ok(total)
}
