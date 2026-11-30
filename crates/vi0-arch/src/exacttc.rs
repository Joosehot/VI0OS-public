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

// ───────────── T4: the first INT8 matrix product (one modulus) ─────────────

use crate::sm70sched::Deps;
use crate::{sm70, sm70bits, sm70fp, sm70ops, sm70sched};
use alloc::{format, string::String, vec::Vec};

/// T4's kernel, built for the addresses of its buffers (as `ccshape`):
/// C[m][n] (int32, row-major) = sum over k of A[m][k] Bt[n][k] (int8, both with k contiguous:
/// B is given transposed).
pub struct Gemm1 {
    pub words: Vec<u32>,
    pub registers: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

const BM: u32 = 128;
const BN: u32 = 64;

fn deps(inst: &mut Inst, d: Deps) {
    sm70sched::apply(inst, &d).expect("deps in range");
}

fn dd(delay: u8, wr: Option<u8>, rd: Option<u8>, wait: u8) -> Deps {
    Deps { delay, yld: false, wr_bar: wr, rd_bar: rd, wait_mask: wait, reuse_mask: 0 }
}

/// One buffer must not cross a 4 GB line: the kernel adds to the low word only (as ccshape).
fn window(what: &str, addr: u64, bytes: u64) -> Result<(), String> {
    if (addr & 0xFFFF_FFFF) + bytes > 1 << 32 {
        return Err(format!("{what} at {addr:#x} + {bytes} bytes crosses a 4 GB line"));
    }
    Ok(())
}

/// T4 version 1 (docs/TENSOR.md): 4 warps a block (2 x 2), block tile 128 x 64, warp tile
/// 64 x 32 = 4 x 4 IMMA tiles of 16 x 8, k step 32. The fragments come straight from global
/// memory, one 32-bit load a fragment word (the T3 layout: A word w of tile i = row g + 8 (w & 1)
/// + 16 i, columns 4t + 16 (w >> 1); B word w of tile j = column g + 8 j, rows 4t + 16 w), no
/// shared memory. Scheduling: the 24 loads set scoreboard 0 and read scoreboard 1; the first
/// IMMA waits on 0; the IMMAs have delay 15 (ptxas 12.4's for IMMA, docs/ref/imma_probe.sass); the
/// address adds wait on 1. UNVERIFIED: that delay 15 between IMMAs and the loop's length keep
/// the accumulators and the fragment registers safe (T3 had 4 NOPs after one IMMA).
pub fn gemm1(a: u64, bt: u64, c: u64, m: u32, n: u32, k: u32) -> Result<Gemm1, String> {
    if m % BM != 0 || n % BN != 0 || k % 32 != 0 || !(n / BN).is_power_of_two() {
        return Err(format!("m {m} a multiple of {BM}, n {n} of {BN} (n / {BN} a power of 2), k {k} of 32"));
    }
    window("A", a, m as u64 * k as u64)?;
    window("Bt", bt, n as u64 * k as u64)?;
    window("C", c, 4 * m as u64 * n as u64)?;
    let fe = |e: &dyn core::fmt::Debug| format!("{e:?}");
    let mut l: Vec<Inst> = Vec::new();
    macro_rules! p {
        ($x:expr) => {
            l.push($x.map_err(|e| fe(&e))?)
        };
    }
    let lg = |x: u32| x.trailing_zeros() as u8;
    // R0 thread, R10 block; R2 warp, R3 lane, R4 g, R5 t, R6 wm, R7 wn, R8 bm, R9 bn.
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X));
    p!(sm70ops::s2r(10, sm70ops::SV_CTAID_X));
    p!(sm70bits::shr_imm(2, 0, 5, false));
    p!(sm70bits::lop_imm(3, 0, 31, sm70bits::Logic::And));
    p!(sm70bits::shr_imm(4, 3, 2, false));
    p!(sm70bits::lop_imm(5, 3, 3, sm70bits::Logic::And));
    p!(sm70bits::shr_imm(6, 2, 1, false));
    p!(sm70bits::lop_imm(7, 2, 1, sm70bits::Logic::And));
    p!(sm70bits::shr_imm(8, 10, lg(n / BN), false));
    p!(sm70bits::lop_imm(9, 10, n / BN - 1, sm70bits::Logic::And));
    // R11 = the A row (bm 128 + wm 64 + g); R12 = the B row of Bt (bn 64 + wn 32 + g);
    // R13 = C's column (bn 64 + wn 32 + 2t).
    p!(sm70fp::imad_imm(11, 8, BM, 4));
    p!(sm70fp::imad_imm(11, 6, 64, 11));
    p!(sm70fp::imad_imm(12, 9, BN, 4));
    p!(sm70fp::imad_imm(12, 7, 32, 12));
    p!(sm70ops::shl_imm(14, 5, 1));
    p!(sm70fp::imad_imm(13, 9, BN, 14));
    p!(sm70fp::imad_imm(13, 7, 32, 13));
    // Pairs: A at R20, Bt at R22, C at R24.
    p!(sm70::mov_imm(20, a as u32));
    p!(sm70fp::imad_imm(20, 11, k, 20));
    p!(sm70fp::imad_imm(20, 5, 4, 20));
    p!(sm70::mov_imm(21, (a >> 32) as u32));
    p!(sm70::mov_imm(22, bt as u32));
    p!(sm70fp::imad_imm(22, 12, k, 22));
    p!(sm70fp::imad_imm(22, 5, 4, 22));
    p!(sm70::mov_imm(23, (bt >> 32) as u32));
    p!(sm70::mov_imm(24, c as u32));
    p!(sm70fp::imad_imm(24, 11, 4 * n, 24));
    p!(sm70fp::imad_imm(24, 13, 4, 24));
    p!(sm70::mov_imm(25, (c >> 32) as u32));
    p!(sm70::mov_imm(26, 0));
    let acc = |i: u32, j: u32| (64 + 16 * i + 4 * j) as u8;
    let fa = |i: u32| (32 + 4 * i) as u8;
    let fb = |j: u32| (48 + 2 * j) as u8;
    for r in 64..128u32 {
        p!(sm70::mov_imm(r as u8, 0));
    }
    // The set-up runs serially (as every kernel of VO's), then a NOP.
    let setup = l.len();
    let kinds: Vec<sm70sched::Kind> = (0..setup).map(|_| sm70sched::Kind::Fixed).collect();
    for (inst, d) in l.iter_mut().zip(sm70sched::serial(&kinds)) {
        deps(inst, d);
    }
    let mut nop = sm70::nop();
    deps(&mut nop, dd(15, None, None, 0x3F));
    l.push(nop);

    // The loop.
    let top = l.len();
    for i in 0..4u32 {
        for w in 0..4u32 {
            let off = i * 16 * k + (w & 1) * 8 * k + (w >> 1) * 16;
            let mut x = sm70ops::load_global_32(fa(i) + w as u8, 20, off as i32).map_err(|e| fe(&e))?;
            deps(&mut x, dd(2, Some(0), Some(1), 0));
            l.push(x);
        }
    }
    for j in 0..4u32 {
        for w in 0..2u32 {
            let off = j * 8 * k + w * 16;
            let mut x = sm70ops::load_global_32(fb(j) + w as u8, 22, off as i32).map_err(|e| fe(&e))?;
            deps(&mut x, dd(2, Some(0), Some(1), 0));
            l.push(x);
        }
    }
    let mut first = true;
    for i in 0..4u32 {
        for j in 0..4u32 {
            let x = imma_16832_s8(acc(i, j), fa(i), fb(j), acc(i, j), false, 0).map_err(|e| format!("{e}"))?;
            let mut x = x;
            deps(&mut x, dd(15, None, None, if first { 1 } else { 0 }));
            first = false;
            l.push(x);
        }
    }
    let mut x = sm70ops::iadd3_imm(20, 20, 32).map_err(|e| fe(&e))?;
    deps(&mut x, dd(6, None, None, 2));
    l.push(x);
    let mut x = sm70ops::iadd3_imm(22, 22, 32).map_err(|e| fe(&e))?;
    deps(&mut x, dd(6, None, None, 0));
    l.push(x);
    let mut x = sm70ops::iadd3_imm(26, 26, 1).map_err(|e| fe(&e))?;
    deps(&mut x, dd(6, None, None, 0));
    l.push(x);
    let mut x = sm70ops::isetp_imm(0, sm70ops::Cmp::Lt, false, 26, k / 32).map_err(|e| fe(&e))?;
    deps(&mut x, dd(13, None, None, 0));
    l.push(x);
    let here = (l.len() as i32 + 1) * 16;
    let mut x = sm70ops::bra(top as i32 * 16 - here, Some((0, false))).map_err(|e| fe(&e))?;
    deps(&mut x, dd(15, None, None, 0));
    l.push(x);

    // After the loop: NOPs, then the 64 stores, serially (a NOP before each, VO's rule).
    for _ in 0..4 {
        let mut x = sm70::nop();
        deps(&mut x, dd(15, None, None, 0x3F));
        l.push(x);
    }
    for i in 0..4u32 {
        for j in 0..4u32 {
            for w in 0..4u32 {
                let off = i * 16 * 4 * n + (w >> 1) * 8 * 4 * n + j * 8 * 4 + (w & 1) * 4;
                let mut x = sm70::nop();
                deps(&mut x, dd(15, None, None, 0x3F));
                l.push(x);
                let mut x = sm70::store_global_32(24, acc(i, j) + w as u8, off as i32).map_err(|e| fe(&e))?;
                deps(&mut x, dd(15, None, Some(1), 0x3F));
                l.push(x);
            }
        }
    }
    let mut x = sm70::exit();
    deps(&mut x, dd(15, None, None, 0x3F));
    l.push(x);
    Ok(Gemm1 {
        words: l.iter().flat_map(|i| i.iter().copied()).collect(),
        registers: 128 + sm70::RESERVED_GPRS,
        grid: [(m / BM) * (n / BN), 1, 1],
        block: [128, 1, 1],
    })
}
