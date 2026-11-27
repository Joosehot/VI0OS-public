//! Speed kernels: loops of fused multiply-adds on registers only, in shapes the card can
//! compare. `chains` independent chains a thread, taken round-robin, so that two FFMAs of
//! the same chain stand as far apart as they can.
//! Registers: R0 is the counter, R1 holds mul, R2+c is chain c's accumulator, R2+n+c holds
//! add[c], and R(2+2n):R(3+2n) is the address pair. The count is 2n+6 (fact (c)).
//! Fact (b): a NOP stands right before every store. Fact (d): the result is the only check.
//! Timed adds no NOPs. The reference puts a NOP after an instruction whose execution
//! latency is above 1, and no instruction used here has that, as `crate::sm70timed`
//! states. The words are the same for every Sched except word 3.

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::kernels::Kernel;
use crate::sm70::{self, Inst};
use crate::sm70fp as fp;
use crate::sm70ops::{self as ops, Cmp};
use crate::sm70sched::{self as sched, Kind};

pub const MAX_CHAINS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape { pub chains: u8, pub per_round: u32, pub rounds: u32, pub mul: f32, pub add: [f32; 8], pub out: u64 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sched { Serial { delay: u8 }, Timed }

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Chains { chains: u8 },
    PerRound { per_round: u32, chains: u8 },
    Rounds { rounds: u32 },
    Unaligned { out: u64 },
    Crosses4GiB { out: u64 },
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
            Error::Chains { chains } => write!(f, "{chains} chains: a thread has 1 to {MAX_CHAINS}"),
            Error::PerRound { per_round, chains } => write!(f, "{per_round} multiply-adds a round is not a positive multiple of {chains} chains at most 64"),
            Error::Rounds { rounds } => write!(f, "{rounds} rounds: at least 1 is needed"),
            Error::Unaligned { out } => write!(f, "out {out:#x} is not a multiple of 4 bytes"),
            Error::Crosses4GiB { out } => write!(f, "out {out:#x} plus 32 bytes passes a 4 GiB boundary"),
            Error::Delay { delay } => write!(f, "delay {delay}: a delay must be 1 to 15"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
            Error::Timed(e) => write!(f, "timed scheduling: {e}"),
        }
    }
}

/// The kernel. See the module comment for its registers and order.
/// Loop: per_round FFMAs, IADD3 R0 += 1, ISETP.LT.U32 P0 = R0 < rounds, @P0 BRA back by
/// (per_round + 3) * 16 bytes. The offset counts from after the BRA (`sm70ops::bra`).
/// Under Sched::Serial the delay must be 1 to 15 (the reference's MIN_INSTR_DELAY is 1).
pub fn build(shape: &Shape, sched: Sched) -> Result<Kernel, Error> {
    let n = shape.chains;
    if n == 0 || n as usize > MAX_CHAINS { return Err(Error::Chains { chains: n }); }
    let pr = shape.per_round;
    if pr == 0 || pr % n as u32 != 0 || pr > 64 { return Err(Error::PerRound { per_round: pr, chains: n }); }
    if shape.rounds == 0 { return Err(Error::Rounds { rounds: shape.rounds }); }
    if shape.out % 4 != 0 { return Err(Error::Unaligned { out: shape.out }); }
    if (shape.out & 0xFFFF_FFFF) + 32 > 1 << 32 { return Err(Error::Crosses4GiB { out: shape.out }); }
    if let Sched::Serial { delay } = sched {
        if delay < crate::sm70timed::MIN_DELAY || delay > 15 { return Err(Error::Delay { delay }); }
    }
    let (e, o, p) = (Error::Encode, Error::Ops, Error::Fp);
    let pair = 2 + 2 * n;
    let mut l: Vec<(Inst, String)> = Vec::new();
    l.push((sm70::mov_imm(0, 0).map_err(e)?, "MOV R0, 0".into()));
    l.push((sm70::mov_imm(1, shape.mul.to_bits()).map_err(e)?, format!("MOV R1, {:#x}", shape.mul.to_bits())));
    for c in 0..n {
        let (acc, add) = (2 + c, 2 + n + c);
        l.push((sm70::mov_imm(acc, 0x3F80_0000).map_err(e)?, format!("MOV R{acc}, 0x3f800000")));
        let b = shape.add[c as usize].to_bits();
        l.push((sm70::mov_imm(add, b).map_err(e)?, format!("MOV R{add}, {b:#x}")));
    }
    for k in 0..pr {
        let c = (k % n as u32) as u8;
        let (acc, add) = (2 + c, 2 + n + c);
        l.push((fp::ffma(acc, acc, 1, add).map_err(p)?, format!("FFMA R{acc}, R{acc}, R1, R{add}")));
    }
    l.push((ops::iadd3_imm(0, 0, 1).map_err(o)?, "IADD3 R0, R0, 1, RZ".into()));
    l.push((ops::isetp_imm(0, Cmp::Lt, false, 0, shape.rounds).map_err(o)?, format!("ISETP.LT.U32 P0, R0, {}", shape.rounds)));
    let back = -((pr as i32 + 3) * 16);
    l.push((ops::bra(back, Some((0, false))).map_err(o)?, format!("@P0 BRA {back}")));
    for c in 0..n {
        let a = shape.out + 4 * c as u64;
        l.push((sm70::mov_imm(pair, a as u32).map_err(e)?, format!("MOV R{pair}, {:#x}", a as u32)));
        l.push((sm70::mov_imm(pair + 1, (a >> 32) as u32).map_err(e)?, format!("MOV R{}, {:#x}", pair + 1, a >> 32)));
        l.push((sm70::nop(), "NOP".into()));
        l.push((sm70::store_global_32(pair, 2 + c, 0).map_err(e)?, format!("STG.E.32 [R{pair}.64], R{}", 2 + c)));
    }
    l.push((sm70::exit(), "EXIT".into()));

    let mut code: Vec<Inst> = l.iter().map(|x| x.0).collect();
    match sched {
        Sched::Serial { delay } => {
            let kinds = code
                .iter()
                .map(|i| {
                    fp::kind_of(i).ok_or(Error::Timed(crate::sm70timed::Error::UnknownOpcode {
                        opcode: i[0] & 0xFFF,
                    }))
                })
                .collect::<Result<Vec<Kind>, Error>>()?;
            for (inst, mut d) in code.iter_mut().zip(sched::serial(&kinds)) {
                d.delay = delay;
                sched::apply(inst, &d).map_err(Error::Sched)?;
            }
        }
        Sched::Timed => crate::sm70timed::apply(&mut code).map_err(Error::Timed)?,
    }
    let words = code.iter().flatten().copied().collect();
    let listing = l.into_iter().enumerate().map(|(i, (_, t))| format!("{:04x}: {}", i * 16, t)).collect();
    Ok(Kernel { words, registers: pair as u32 + 1 + 1 + sm70::RESERVED_GPRS, listing })
}

/// Floating-point operations of a launch: two for each multiply-add of every thread.
pub fn operations(shape: &Shape, threads: u64) -> u64 {
    2 * shape.rounds as u64 * shape.per_round as u64 * threads
}

/// Multiply-adds each chain does in all: rounds * per_round / chains.
pub fn chain_result_steps(shape: &Shape) -> u64 {
    if shape.chains == 0 { return 0; }
    shape.rounds as u64 * shape.per_round as u64 / shape.chains as u64
}
