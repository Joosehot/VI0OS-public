//! Two real kernels for SM70+ (Ada, SM89): add_arrays and loop_sum, built from
//! `crate::sm70`, `crate::sm70ops` and scheduled by `crate::sm70sched::serial`.
//! Fact (b): a NOP stands right before every store. Fact (c): the register count
//! is the highest general register used + 1 + `crate::sm70::RESERVED_GPRS`.

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::sm70::{self, Inst};
use crate::sm70ops::{self as ops, Cmp};
use crate::sm70sched::{self as sched, Kind};

/// What made a kernel impossible to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BlockNotPowerOfTwo { block_x: u32 },
    ArrayCrosses4GiB { name: &'static str, address: u64, count: u32 },
    Unaligned { name: &'static str, address: u64 },
    CountNotMultiple { count: u32, block_x: u32 },
    Empty,
    /// loop_sum with this n would never finish: the counter wraps to 0 and stays <= n.
    LoopNeverEnds { n: u32 },
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Sched(crate::sm70sched::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::BlockNotPowerOfTwo { block_x } => {
                write!(f, "block size {block_x} is not a power of two (1, 2, 4, ...)")
            }
            Error::ArrayCrosses4GiB { name, address, count } => write!(
                f,
                "array {name} at {address:#x} with {count} words passes a 4 GiB boundary: its low half plus {} bytes is above 32 bits",
                u64::from(count) * 4
            ),
            Error::Unaligned { name, address } => {
                write!(f, "array {name} at {address:#x} is not a multiple of 4 bytes")
            }
            Error::CountNotMultiple { count, block_x } => {
                write!(f, "count {count} is not a positive multiple of block size {block_x}")
            }
            Error::Empty => write!(f, "the arrays hold no words: count must be at least 1"),
            Error::LoopNeverEnds { n } => write!(
                f,
                "loop_sum with n = {n} never ends: the 32-bit counter wraps to 0, which is always <= n"
            ),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
        }
    }
}

/// A kernel's instruction words, its descriptor register count (fact (c)) and a listing.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub words: Vec<u32>,
    pub registers: u32,
    pub listing: Vec<String>,
}

/// Grid [count / block_x, 1, 1] and block [block_x, 1, 1]: exactly `count` threads.
pub fn grid_for(count: u32, block_x: u32) -> Result<([u32; 3], [u32; 3]), Error> {
    if count == 0 {
        return Err(Error::Empty);
    }
    if block_x == 0 || count % block_x != 0 {
        return Err(Error::CountNotMultiple { count, block_x });
    }
    let _ = format!("");
    Ok(([count / block_x, 1, 1], [block_x, 1, 1]))
}

type Line = (Inst, Kind, String);

/// Schedules every instruction by `sm70sched::serial` over the kinds, applies it, and
/// sets the register count of fact (c): highest GPR + 1 + `sm70::RESERVED_GPRS`.
fn finish(lines: Vec<Line>, highest_gpr: u32) -> Result<Kernel, Error> {
    let kinds: Vec<Kind> = lines.iter().map(|l| l.1).collect();
    let deps = sched::serial(&kinds);
    let mut words = Vec::new();
    let mut listing = Vec::new();
    for (n, ((mut inst, _, text), d)) in lines.into_iter().zip(deps.iter()).enumerate() {
        sched::apply(&mut inst, d).map_err(Error::Sched)?;
        words.extend_from_slice(&inst);
        listing.push(format!("{:04x}: {}", n * 16, text));
    }
    Ok(Kernel { words, registers: highest_gpr + 1 + sm70::RESERVED_GPRS, listing })
}

fn check_array(name: &'static str, address: u64, count: u32) -> Result<(), Error> {
    if address % 4 != 0 {
        return Err(Error::Unaligned { name, address });
    }
    if (address & 0xFFFF_FFFF) + 4 * u64::from(count) > 1 << 32 {
        return Err(Error::ArrayCrosses4GiB { name, address, count });
    }
    Ok(())
}

/// out[i] = a[i] + b[i], i = ctaid.x * block_x + tid.x (shift by log2 block_x).
/// Registers: R0 byte offset 4*i, R1 tid, R2:R3 and R6:R7 address pairs, R4 and R5 data,
/// so the count is 7 + 1 + 2 = 10 (fact (c)). Each element address is the array's high
/// half and its low half + 4*i: the low half never carries (checked here). A NOP stands
/// right before the store (fact (b)). S2R is scheduled as `Kind::Load` (variable latency).
pub fn add_arrays(a: u64, b: u64, out: u64, count: u32, block_x: u32) -> Result<Kernel, Error> {
    if !block_x.is_power_of_two() {
        return Err(Error::BlockNotPowerOfTwo { block_x });
    }
    if count == 0 {
        return Err(Error::Empty);
    }
    check_array("a", a, count)?;
    check_array("b", b, count)?;
    check_array("out", out, count)?;
    let o = Error::Ops;
    let e = Error::Encode;
    let sh = block_x.trailing_zeros() as u8;
    let mut l: Vec<Line> = Vec::new();
    l.push((ops::s2r(0, ops::SV_CTAID_X).map_err(o)?, Kind::Load, "S2R R0, SR_CTAID.X".into()));
    l.push((ops::s2r(1, ops::SV_TID_X).map_err(o)?, Kind::Load, "S2R R1, SR_TID.X".into()));
    l.push((ops::shl_imm(0, 0, sh).map_err(o)?, Kind::Fixed, format!("SHL R0, R0, {sh}")));
    l.push((ops::iadd3(0, 0, 1).map_err(o)?, Kind::Fixed, "IADD3 R0, R0, R1, RZ".into()));
    l.push((ops::shl_imm(0, 0, 2).map_err(o)?, Kind::Fixed, "SHL R0, R0, 2".into()));
    for (lo, dst, addr) in [(2u8, 4u8, a), (6, 5, b)] {
        l.push((sm70::mov_imm(lo, addr as u32).map_err(e)?, Kind::Fixed, format!("MOV R{lo}, {:#x}", addr as u32)));
        l.push((sm70::mov_imm(lo + 1, (addr >> 32) as u32).map_err(e)?, Kind::Fixed, format!("MOV R{}, {:#x}", lo + 1, addr >> 32)));
        l.push((ops::iadd3(lo, lo, 0).map_err(o)?, Kind::Fixed, format!("IADD3 R{lo}, R{lo}, R0, RZ")));
        l.push((ops::load_global_32(dst, lo, 0).map_err(o)?, Kind::Load, format!("LDG.E.32 R{dst}, [R{lo}.64]")));
    }
    l.push((ops::iadd3(4, 4, 5).map_err(o)?, Kind::Fixed, "IADD3 R4, R4, R5, RZ".into()));
    l.push((sm70::mov_imm(2, out as u32).map_err(e)?, Kind::Fixed, format!("MOV R2, {:#x}", out as u32)));
    l.push((sm70::mov_imm(3, (out >> 32) as u32).map_err(e)?, Kind::Fixed, format!("MOV R3, {:#x}", out >> 32)));
    l.push((ops::iadd3(2, 2, 0).map_err(o)?, Kind::Fixed, "IADD3 R2, R2, R0, RZ".into()));
    l.push((sm70::nop(), Kind::Nop, "NOP".into()));
    l.push((sm70::store_global_32(2, 4, 0).map_err(e)?, Kind::Store, "STG.E.32 [R2.64], R4".into()));
    l.push((sm70::exit(), Kind::Exit, "EXIT".into()));
    finish(l, 7)
}

/// One thread: R0 sum = 0, R1 counter = 1; `ISETP.GT.U32 P0 = R1 > n` and `@P0 BRA` past the
/// loop, so n = 0 stores 0 without entering it. Loop: sum += ctr, ctr += 1,
/// `ISETP.LE.U32 P0 = R1 <= n`, `@P0 BRA` back. Offsets count from the address after the
/// BRA (set_rel_offset: target - ip - 4 words): +64 bytes to skip, -64 bytes back.
/// n = u32::MAX would never end (the counter wraps to 0 <= n), so it returns
/// `Error::LoopNeverEnds`. `out` must be a multiple of 4 (`Error::Unaligned`).
/// Registers R0..R3: count 6.
pub fn loop_sum(n: u32, out: u64) -> Result<Kernel, Error> {
    check_array("out", out, 1)?;
    if n == u32::MAX {
        return Err(Error::LoopNeverEnds { n });
    }
    let o = Error::Ops;
    let e = Error::Encode;
    let mut l: Vec<Line> = Vec::new();
    l.push((sm70::mov_imm(0, 0).map_err(e)?, Kind::Fixed, "MOV R0, 0".into()));
    l.push((sm70::mov_imm(1, 1).map_err(e)?, Kind::Fixed, "MOV R1, 1".into()));
    l.push((ops::isetp_imm(0, Cmp::Gt, false, 1, n).map_err(o)?, Kind::Compare, format!("ISETP.GT.U32 P0, R1, {n}")));
    l.push((ops::bra(64, Some((0, false))).map_err(o)?, Kind::Branch, "@P0 BRA 0x0080".into()));
    l.push((ops::iadd3(0, 0, 1).map_err(o)?, Kind::Fixed, "IADD3 R0, R0, R1, RZ".into()));
    l.push((ops::iadd3_imm(1, 1, 1).map_err(o)?, Kind::Fixed, "IADD3 R1, R1, 1, RZ".into()));
    l.push((ops::isetp_imm(0, Cmp::Le, false, 1, n).map_err(o)?, Kind::Compare, format!("ISETP.LE.U32 P0, R1, {n}")));
    l.push((ops::bra(-64, Some((0, false))).map_err(o)?, Kind::Branch, "@P0 BRA 0x0040".into()));
    l.push((sm70::mov_imm(2, out as u32).map_err(e)?, Kind::Fixed, format!("MOV R2, {:#x}", out as u32)));
    l.push((sm70::mov_imm(3, (out >> 32) as u32).map_err(e)?, Kind::Fixed, format!("MOV R3, {:#x}", out >> 32)));
    l.push((sm70::nop(), Kind::Nop, "NOP".into()));
    l.push((sm70::store_global_32(2, 0, 0).map_err(e)?, Kind::Store, "STG.E.32 [R2.64], R0".into()));
    l.push((sm70::exit(), Kind::Exit, "EXIT".into()));
    finish(l, 3)
}
