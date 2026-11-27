//! Fills a region of card memory with 32-bit floats by a rule the host can repeat.
//! Fact (a): every encoder used here (S2R, IMAD imm, MOV imm, NOP, STG, EXIT) has run on the card.
//! Fact (b): a NOP stands right before the store. Fact (c): registers R0..R4, so the count is
//! 4 + 1 + `crate::sm70::RESERVED_GPRS` = 7. Fact (d): a wrong scheduling word gives wrong
//! values, not an exception: check the memory against `value`.
//! A placement whose low address half plus its size passes 32 bits is refused (no carry).
//! A serial schedule's delay must be `crate::sm70sched::SERIAL_DELAY` to 15: every stall here
//! feeds an address register (R0, R2, R3) or the store's data register R4, and a shorter stall
//! would store a stale value or to a stale address outside the region.

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::fpbench::Sched;
use crate::kernels::Kernel;
use crate::sm70::{self, Inst};
use crate::sm70fp as fp;
use crate::sm70ops as ops;

/// Element `index` holds first + step * (index mod wrap), wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule { pub first: u32, pub step: u32, pub wrap: u32 }

/// What made a rule, a kernel or a launch shape impossible.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Wrap { wrap: u32 },
    NotNormal { first: u32 },
    MantissaOverflow { first: u32, step: u32, wrap: u32 },
    Empty,
    CountAboveWrap { count: u32, wrap: u32 },
    BlockX { block_x: u32 },
    NotMultiple { count: u32, block_x: u32 },
    Unaligned { base: u64 },
    Crosses4GiB { base: u64, bytes: u64 },
    Delay { delay: u8 },
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Sched(crate::sm70sched::Error),
    Timed(crate::sm70timed::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Wrap { wrap } => write!(f, "wrap {wrap} is not a power of two from 1 to 2^24"),
            Error::NotNormal { first } => write!(f, "first {first:#010x} has exponent field 0 or 255: not a finite normal float"),
            Error::MantissaOverflow { first, step, wrap } => write!(f, "first {first:#010x} mantissa plus step {step} * (wrap {wrap} - 1) reaches 2^23: the exponent would change"),
            Error::Empty => write!(f, "count is 0: at least one element is needed"),
            Error::CountAboveWrap { count, wrap } => write!(f, "count {count} is above wrap {wrap}: one run holds at most wrap elements"),
            Error::BlockX { block_x } => write!(f, "block size {block_x} is not 1 to 1024"),
            Error::NotMultiple { count, block_x } => write!(f, "count {count} is not a positive multiple of block size {block_x}"),
            Error::Unaligned { base } => write!(f, "base {base:#x} is not a multiple of 4 bytes"),
            Error::Crosses4GiB { base, bytes } => write!(f, "base {base:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::Delay { delay } => write!(f, "delay {delay}: a serial delay must be SERIAL_DELAY ({}) to 15", crate::sm70sched::SERIAL_DELAY),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
            Error::Timed(e) => write!(f, "timed scheduling: {e}"),
        }
    }
}

/// Registers of the fill kernel: highest R4 + 1 + 2 reserved (fact (c)).
pub const REGISTERS: u32 = 7;

/// The bit pattern of element `index`: first + step * (index mod wrap), wrapping.
pub fn value(rule: &Rule, index: u64) -> u32 {
    let i = if rule.wrap == 0 { index } else { index % rule.wrap as u64 };
    rule.first.wrapping_add(rule.step.wrapping_mul(i as u32))
}

/// Wrap a power of two up to 2^24; every value a finite normal float of first's exponent.
pub fn check_rule(rule: &Rule) -> Result<(), Error> {
    let Rule { first, step, wrap } = *rule;
    if !wrap.is_power_of_two() || wrap > 1 << 24 { return Err(Error::Wrap { wrap }); }
    let e = first >> 23 & 0xFF;
    if e == 0 || e == 255 { return Err(Error::NotNormal { first }); }
    if (first & 0x7F_FFFF) as u64 + step as u64 * (wrap as u64 - 1) >= 1 << 23 {
        return Err(Error::MantissaOverflow { first, step, wrap });
    }
    Ok(())
}

/// One run: thread i (= ctaid.x * block_x + tid.x) stores first + step * i at base + 4 * i.
/// Registers: R0 i, R1 tid (scratch), R2:R3 the address pair, R4 the value.
/// Launch exactly `count` threads (`grid_for_fill`); the kernel does not check i.
/// `Sched::Serial { delay }` needs `crate::sm70sched::SERIAL_DELAY` <= delay <= 15.
pub fn fill(base: u64, count: u32, rule: &Rule, block_x: u32, sched: Sched) -> Result<Kernel, Error> {
    if count == 0 { return Err(Error::Empty); }
    if count > rule.wrap { return Err(Error::CountAboveWrap { count, wrap: rule.wrap }); }
    if block_x == 0 || block_x > 1024 { return Err(Error::BlockX { block_x }); }
    if base % 4 != 0 { return Err(Error::Unaligned { base }); }
    let bytes = 4 * count as u64;
    if (base & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { base, bytes }); }
    check_rule(rule)?;
    if let Sched::Serial { delay } = sched {
        if delay < crate::sm70sched::SERIAL_DELAY || delay > 15 { return Err(Error::Delay { delay }); }
    }
    let (e, o, p) = (Error::Encode, Error::Ops, Error::Fp);
    let (lo, hi) = (base as u32, (base >> 32) as u32);
    let l: Vec<(Inst, String)> = alloc::vec![
        (ops::s2r(0, ops::SV_CTAID_X).map_err(o)?, "S2R R0, SR_CTAID.X".into()),
        (ops::s2r(1, ops::SV_TID_X).map_err(o)?, "S2R R1, SR_TID.X".into()),
        (fp::imad_imm(0, 0, block_x, 1).map_err(p)?, format!("IMAD R0, R0, {block_x}, R1")),
        (sm70::mov_imm(4, rule.first).map_err(e)?, format!("MOV R4, {:#x}", rule.first)),
        (fp::imad_imm(4, 0, rule.step, 4).map_err(p)?, format!("IMAD R4, R0, {}, R4", rule.step)),
        (sm70::mov_imm(2, lo).map_err(e)?, format!("MOV R2, {lo:#x}")),
        (sm70::mov_imm(3, hi).map_err(e)?, format!("MOV R3, {hi:#x}")),
        (fp::imad_imm(2, 0, 4, 2).map_err(p)?, "IMAD R2, R0, 4, R2".into()),
        (sm70::nop(), "NOP".into()),
        (sm70::store_global_32(2, 4, 0).map_err(e)?, "STG.E.32 [R2.64], R4".into()),
        (sm70::exit(), "EXIT".into()),
    ];
    let mut code: Vec<Inst> = l.iter().map(|x| x.0).collect();
    match sched {
        Sched::Serial { delay } => {
            let kinds = code.iter().map(|i| fp::kind_of(i).ok_or(Error::Timed(
                crate::sm70timed::Error::UnknownOpcode { opcode: i[0] & 0xFFF })))
                .collect::<Result<Vec<_>, Error>>()?;
            for (inst, mut d) in code.iter_mut().zip(crate::sm70sched::serial(&kinds)) {
                d.delay = delay;
                crate::sm70sched::apply(inst, &d).map_err(Error::Sched)?;
            }
        }
        Sched::Timed => crate::sm70timed::apply(&mut code).map_err(Error::Timed)?,
    }
    let words = code.iter().flatten().copied().collect();
    let listing = l.into_iter().enumerate().map(|(i, (_, t))| format!("{:04x}: {}", i * 16, t)).collect();
    Ok(Kernel { words, registers: REGISTERS, listing })
}

/// Grid [count / block_x, 1, 1] and block [block_x, 1, 1]: exactly `count` threads.
pub fn grid_for_fill(count: u32, block_x: u32) -> Result<([u32; 3], [u32; 3]), Error> {
    if count == 0 { return Err(Error::Empty); }
    if block_x == 0 || block_x > 1024 { return Err(Error::BlockX { block_x }); }
    if count % block_x != 0 { return Err(Error::NotMultiple { count, block_x }); }
    Ok(([count / block_x, 1, 1], [block_x, 1, 1]))
}

/// The (first element, count) of each launch, each run starting at a multiple of wrap.
pub fn runs(total: u64, rule: &Rule) -> Vec<(u64, u32)> {
    let w = rule.wrap as u64;
    let mut v = Vec::new();
    if w == 0 { return v; }
    let mut s = 0;
    while s < total {
        let c = (total - s).min(w);
        v.push((s, c as u32));
        s += c;
    }
    v
}
