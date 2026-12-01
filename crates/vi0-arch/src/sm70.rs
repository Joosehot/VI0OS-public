// Portions adapted from Mesa NAK sm70_encode.rs, Copyright (c) 2022 Collabora, Ltd., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! SM70+ (Volta through Ada) 128-bit instructions, as NAK's `sm70_encode.rs` encodes them,
//! and one tiny kernel that stores one 32-bit value at one 64-bit address.
//!
//! Bit n of an `Inst` is bit n%32 of word n/32 (BitView over `[u32; 4]`).
//! Every instruction gets `set_pred` with no predicate: bits 12..15 = 7 (PT), bit 15 = 0.
//! The scheduling word (`set_instr_deps`) is NOT given by the encoder; NAK's scheduler
//! fills it. We choose a safe fixed value ourselves: delay 105..109 = 15, yld 109 = 0,
//! wr_bar 110..113 = 7, rd_bar 113..116 = 7, wait mask 116..122 = 0, reuse 122..126 = 0,
//! so word 3 = 0x000FFE00.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

pub type Inst = [u32; 4];

/// General registers store_program uses: R0, R1 (address pair) and R2 (value).
pub const REGISTERS: u32 = 3;
/// GPRs Volta+ burns for the program counter (ShaderModel70::hw_reserved_gprs).
pub const RESERVED_GPRS: u32 = 2;
/// The value to pass as `Launch.registers` (QMD REGISTER_COUNT_V): num_gprs must cover
/// the registers used plus the 2 GPRs Volta+ burns for the program counter.
pub const REGISTER_COUNT: u32 = REGISTERS + RESERVED_GPRS;
/// ShaderModel70::num_regs(GPR) = 255 - hw_reserved_gprs (2) = 253, so R0..R252; 255 is RZ.
pub const MAX_GPR: u8 = 252;

const DEPS: u32 = 0x000F_FE00;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register { reg: u8 },
    PairUnaligned { reg: u8 },
    Offset { offset: i32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Register { reg } => write!(f, "register R{reg} is above R252, the last general register (253 = 255 minus 2 reserved)"),
            Error::PairUnaligned { reg } => write!(f, "address register pair must start at an even register, got R{reg}"),
            Error::Offset { offset } => write!(f, "offset {offset} does not fit the signed 24-bit field 40..64"),
        }
    }
}

fn gpr(reg: u8) -> Result<u32, Error> {
    if reg > MAX_GPR { Err(Error::Register { reg }) } else { Ok(reg as u32) }
}

/// Opcode in the low bits plus the always-true predicate (12..15 = 7) and our deps word.
fn base(op: u32) -> Inst {
    [op | 7 << 12, 0, 0, DEPS]
}

/// OpMov, non-uniform, immediate source: `encode_alu(0x002, dst, None, imm, None)`.
/// opcode 0..9 = 0x002, form 9..12 = 4 (imm in src1), dst 16..24 (set_dst),
/// imm 32..64 (encode_alu_imm), quad_lanes 72..76 = 0xF (all lanes).
pub fn mov_imm(dst: u8, value: u32) -> Result<Inst, Error> {
    let mut i = base(0x002 | 4 << 9);
    i[0] |= gpr(dst)? << 16;
    i[1] = value;
    i[2] = 0xF << 8;
    Ok(i)
}

/// OpSt, global space, SM73+ form: opcode 0..12 = 0x986; address register 24..32
/// (set_reg_addr) with the 64-bit flag bit 90; uniform address = zero UGPR (63) at 64..70
/// (set_ureg_addr), whose 64-bit bit 72 = 1; data 32..40 (set_reg_src); offset 40..64;
/// set_mem_access: mem type 73..76 = 4 (B32), order 77..81 = 7 (Strong GPU, SM80+),
/// eviction 84..87 = 1 (Normal); bit 91 = 1 (UGPR mode).
pub fn store_global_32(address_lo: u8, value: u8, offset: i32) -> Result<Inst, Error> {
    store_global_type(address_lo, value, offset, 4)
}

/// STG.E.128: `store_global_32` with mem type 73..76 = 6 (B128), as ptxas 12.4 (sm_89) writes
/// `STG.E.128 [R2.64+0x10], R8` (second word 0x000fe2000c101d04 against B32's ...1904: only the
/// mem type differs). The four values in value..value+3, value a multiple of 4; the address a
/// multiple of 16. Run on the card (2026-11-30, ccshape knob 128): right against the CPU.
pub fn store_global_128(address_lo: u8, value: u8, offset: i32) -> Result<Inst, Error> {
    if value % 4 != 0 || value > MAX_GPR - 3 {
        return Err(Error::Register { reg: value });
    }
    store_global_type(address_lo, value, offset, 6)
}

/// STG.E.64: `store_global_32` with mem type 73..76 = 5 (B64), as ptxas 12.4 (sm_89) writes
/// `STG.E.64 [R2.64+0x80], R4` (docs/ref/stg64_probe.sass: second word 0x000fe8000c101b04 against
/// B32's ...1904 and B128's ...1d04: only the mem type differs). The two values in value, value + 1,
/// value even; the address a multiple of 8.
pub fn store_global_64(address_lo: u8, value: u8, offset: i32) -> Result<Inst, Error> {
    if value % 2 != 0 || value > MAX_GPR - 1 {
        return Err(Error::Register { reg: value });
    }
    store_global_type(address_lo, value, offset, 5)
}

fn store_global_type(address_lo: u8, value: u8, offset: i32, ty: u32) -> Result<Inst, Error> {
    let lo = gpr(address_lo)?;
    gpr(address_lo.saturating_add(1)).map_err(|_| Error::Register { reg: address_lo.saturating_add(1) })?;
    if address_lo % 2 != 0 {
        return Err(Error::PairUnaligned { reg: address_lo });
    }
    let data = gpr(value)?;
    if !(-0x80_0000..=0x7F_FFFF).contains(&offset) {
        return Err(Error::Offset { offset });
    }
    let mut i = base(0x986);
    i[0] |= lo << 24;
    i[1] = data | ((offset as u32) & 0xFF_FFFF) << 8;
    i[2] = 63 | 1 << 8 | ty << 9 | 7 << 13 | 1 << 20 | 1 << 26 | 1 << 27;
    Ok(i)
}

/// OpExit: opcode 0x94d; 84, 85 = 0; predicate 87..90 = 7; not 90 = 0.
pub fn exit() -> Inst {
    let mut i = base(0x94D);
    i[2] = 7 << 23;
    i
}

/// OpNop: opcode 0x918.
pub fn nop() -> Inst {
    base(0x918)
}

/// mov R2 = value, mov R0 = address low, mov R1 = address high, st [R0.64], R2, exit.
/// The value's MOV comes first because of what the real card (RTX 4070) did in runs 17 to
/// 21: with MOV R2 as the instruction right before the store, the store wrote another word
/// than R2's value, every time (delay 1 or 15 in the scheduling word alike); with one or
/// more instructions between them it wrote the value, every time. Why the delay does not
/// cover it is not known (docs/GPU.md).
/// encode_sm70_shader puts nothing before or after the instructions. nvk_shader.c uploads
/// compute code (no header) at 0x80 alignment, with no padding. Whether the hardware needs
/// trailing padding past EXIT (for instruction prefetch) is not certain from the sources
/// given; none is added here.
pub fn store_program(address: u64, value: u32) -> Result<Vec<u32>, Error> {
    let insts = [
        mov_imm(2, value)?,
        mov_imm(0, address as u32)?,
        mov_imm(1, (address >> 32) as u32)?,
        store_global_32(0, 2, 0)?,
        exit(),
    ];
    Ok(insts.iter().flatten().copied().collect())
}

pub fn code_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub fn describe(words: &[u32]) -> Vec<String> {
    words
        .chunks(4)
        .enumerate()
        .map(|(n, c)| {
            if c.len() < 4 {
                return format!("{:04x}: incomplete instruction, {} words left", n * 16, c.len());
            }
            let name = match c[0] & 0xFFF {
                0x802 => "MOV imm",
                0x986 => "STG.E.32",
                0x94D => "EXIT",
                0x918 => "NOP",
                _ => "unknown",
            };
            format!("{:04x}: {:08x} {:08x} {:08x} {:08x}  {}", n * 16, c[0], c[1], c[2], c[3], name)
        })
        .collect()
}
