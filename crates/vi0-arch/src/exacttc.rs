//! Bit-exact Tensor Cores, the INT8 method (docs/TENSOR.md): the SM89 instructions the INT8
//! matrix product needs, beyond `sm80async`'s copies.
//!
//! Every field is read from ptxas 12.4 (`ptxas -arch=sm_89`, read back with `nvdisasm -hex`), on
//! our probe `docs/ref/imma_probe.ptx` (2026-12-01). Bit n is bit n % 32 of word n / 32. The test
//! `tests/exacttc.rs` writes ptxas's words back bit for bit.
//!
//! - `IMMA.16832.S8.S8 R4, R4.ROW, R8.COL, R12` = 0x0000000804047237 / 0x004fde0000405c0c
//!   (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32):
//!   - opcode 0..12 = 0x237, predicate 12..16 (7 = PT);
//!   - D 16..24, A 24..32, B 32..40, C 64..72;
//!   - bits 72..96 = 0x405c (bits 74, 75, 76, 78 and 86), the same in all three IMMAs of the
//!     probe: the shape and types. Which bit means what is not known; they are copied as one value;
//!   - `.SAT` (mma ... .satfinite) sets bit 82.
//!   The registers ptxas gave are D, A and C at multiples of 4 and B at a multiple of 2. These
//!   alignments are kept here; whether the card needs them was not tested.
//! - `LDSM.16.M88.4 R16, [RZ]` = 0x00000000ff10783b / 0x000e220000000200 and
//!   `LDSM.16.M88.2 R10, [0x200]` = 0x00020000ff0a783b / 0x000fe80000000100
//!   (ldmatrix.sync.aligned.m8n8.x4 / .x2 .shared.b16):
//!   - opcode 0..12 = 0x83b, predicate 12..16;
//!   - D 16..24, address register 24..32 (RZ = 255 here);
//!   - offset from bit 40 (0x200 is 0x00020000 in word 1);
//!   - bits 72..74 = 2 for .x4 and 1 for .x2. UNVERIFIED: .x1 = 0 (not in the probe; not offered here).
//!
//! The scheduling word (word 3) is given by the caller; the tests pass ptxas's.
//!
//! Run on the card (T3, tools/tcprobe, 2026-12-01): one warp, one IMMA of this encoder with
//! D = R16, A = R4, B = R8, C = R12. D equals the CPU's A B + C by the PTX ISA's m16n8k32 .s8
//! fragment layout (written out in tools/tcprobe), all 128 words, 21 of 21 runs with different
//! inputs. The IMMA there had 4 NOPs of delay 15 after it; its real latency is not known yet.

use crate::sm70::Inst;
use core::fmt;

pub const IMMA_OPCODE: u32 = 0x237;
pub const LDSM_OPCODE: u32 = 0x83b;
/// IMMA.16832.S8.S8: word 2's bits above C (bits 72..96), as ptxas writes them.
pub const IMMA_16832_S8: u32 = 0x0040_5c00;
/// IMMA's .SAT bit in word 2 (bit 82).
pub const IMMA_SAT: u32 = 1 << 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { field: &'static str, reg: u8 },
    Aligned { field: &'static str, reg: u8, by: u8 },
    Count { count: u8 },
    Offset { offset: i32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { field, reg } => write!(f, "{field} register R{reg} does not fit"),
            Error::Aligned { field, reg, by } => write!(f, "{field} register R{reg} is not at a multiple of {by} (ptxas's alignment)"),
            Error::Count { count } => write!(f, "LDSM .x{count}: only .x2 and .x4 are known (from ptxas)"),
            Error::Offset { offset } => write!(f, "LDSM offset {offset}: 0 to 0xFFFF and a multiple of 16 here"),
        }
    }
}

fn group(field: &'static str, r: u8, by: u8) -> Result<u32, Error> {
    if r as u32 + by as u32 > 255 {
        return Err(Error::Register { field, reg: r });
    }
    if r % by != 0 {
        return Err(Error::Aligned { field, reg: r, by });
    }
    Ok(r as u32)
}

/// IMMA.16832.S8.S8 d, a.ROW, b.COL, c (.SAT if `sat`): d[0..4] = a[0..4] x b[0..2] + c[0..4] for one
/// warp's 16 x 8 x 32 tile, int8 x int8 into int32.
pub fn imma_16832_s8(d: u8, a: u8, b: u8, c: u8, sat: bool, sched: u32) -> Result<Inst, Error> {
    let (d, a, b, c) = (group("D", d, 4)?, group("A", a, 4)?, group("B", b, 2)?, group("C", c, 4)?);
    Ok([
        IMMA_OPCODE | 7 << 12 | d << 16 | a << 24,
        b,
        c | IMMA_16832_S8 | if sat { IMMA_SAT } else { 0 },
        sched,
    ])
}

/// LDSM.16.M88.{2,4} d, [addr + offset]: ldmatrix of 2 or 4 8 x 8 matrices of 16-bit words from
/// shared memory. `addr` = 255 is RZ.
pub fn ldsm_m88(count: u8, d: u8, addr: u8, offset: i32, sched: u32) -> Result<Inst, Error> {
    let field = match count {
        2 => 1,
        4 => 2,
        _ => return Err(Error::Count { count }),
    };
    let d = group("D", d, count)?;
    if !(0..=0xFFFF).contains(&offset) || offset % 16 != 0 {
        return Err(Error::Offset { offset });
    }
    Ok([LDSM_OPCODE | 7 << 12 | d << 16 | (addr as u32) << 24, (offset as u32) << 8, field << 8, sched])
}
