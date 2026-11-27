//! Two floating-point kernels for SM70+ (Ada, SM89): scale_add and matmul.
//! They are built like `crate::kernels`, from `crate::sm70`, `crate::sm70ops` and
//! `crate::sm70fp`, and scheduled by `crate::sm70sched::serial` over the kinds that
//! `crate::sm70fp::kind_of` gives.
//! Fact (c): a NOP stands right before every store, because a store wrote a wrong word
//! when the instruction that set its data register came right before it.
//! Fact (d): the register count is the highest GPR used + 1 + `crate::sm70::RESERVED_GPRS`.
//! No `use` lines: every path is fully qualified, so this section cannot clash with the other.

/// What made a kernel or a launch shape impossible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BlockNotPowerOfTwo { block_x: u32 },
    Empty,
    Unaligned { name: &'static str, address: u64 },
    ArrayCrosses4GiB { name: &'static str, address: u64, bytes: u64 },
    ZeroK,
    ZeroDimension { m: u32, n: u32 },
    BlockZero { block: [u32; 2] },
    BlockTooLarge { block: [u32; 2] },
    NotMultiple { size: u32, block_side: u32 },
    SizeOverflow,
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Sched(crate::sm70sched::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Error::BlockNotPowerOfTwo { block_x } => write!(f, "block size {block_x} is not a power of two (1, 2, 4, ...)"),
            Error::Empty => write!(f, "the arrays hold no words: count must be at least 1"),
            Error::Unaligned { name, address } => write!(f, "array {name} at {address:#x} is not a multiple of 4 bytes"),
            Error::ArrayCrosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary: its low half plus its size is above 32 bits"),
            Error::ZeroK => write!(f, "k is 0: the matrix product needs at least one column of A"),
            Error::ZeroDimension { m, n } => write!(f, "C would be {m} x {n}: both m and n must be at least 1"),
            Error::BlockZero { block } => write!(f, "block [{}, {}] has a side of 0: both sides must be at least 1", block[0], block[1]),
            Error::BlockTooLarge { block } => write!(f, "block [{}, {}] has {} threads: at most 1024", block[0], block[1], u64::from(block[0]) * u64::from(block[1])),
            Error::NotMultiple { size, block_side } => write!(f, "size {size} is not a multiple of block side {block_side}"),
            Error::SizeOverflow => write!(f, "a matrix has more than 2^32 - 1 elements"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
        }
    }
}

/// Row-by-row f32 matrices: A is m x k, B is k x n, and C is m x n.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrices { pub a: u64, pub b: u64, pub c: u64, pub m: u32, pub k: u32, pub n: u32 }

/// Grid [n / block[0], m / block[1], 1] and block [block[0], block[1], 1]: one thread for each element of C.
pub fn grid_for_matrix(m: u32, n: u32, block: [u32; 2]) -> Result<([u32; 3], [u32; 3]), Error> {
    if m == 0 || n == 0 { return Err(Error::ZeroDimension { m, n }); }
    if block[0] == 0 || block[1] == 0 { return Err(Error::BlockZero { block }); }
    if u64::from(block[0]) * u64::from(block[1]) > 1024 { return Err(Error::BlockTooLarge { block }); }
    if n % block[0] != 0 { return Err(Error::NotMultiple { size: n, block_side: block[0] }); }
    if m % block[1] != 0 { return Err(Error::NotMultiple { size: m, block_side: block[1] }); }
    Ok(([n / block[0], m / block[1], 1], [block[0], block[1], 1]))
}

/// The address must be a multiple of 4, and its low half plus 4 * count must not pass 32 bits.
fn check_array(name: &'static str, address: u64, count: u32) -> Result<(), Error> {
    if address % 4 != 0 { return Err(Error::Unaligned { name, address }); }
    let bytes = 4 * u64::from(count);
    if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::ArrayCrosses4GiB { name, address, bytes }); }
    Ok(())
}

/// Takes each instruction's kind from `sm70fp::kind_of` (an unknown opcode is a bug here
/// and panics). It schedules them by `sm70sched::serial`, applies that with `apply`, and
/// sets the register count of fact (d).
fn finish(lines: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)>, highest_gpr: u32) -> Result<crate::kernels::Kernel, Error> {
    let kinds: alloc::vec::Vec<crate::sm70sched::Kind> =
        lines.iter().map(|l| crate::sm70fp::kind_of(&l.0).expect("opcode without a kind")).collect();
    let deps = crate::sm70sched::serial(&kinds);
    let mut words = alloc::vec::Vec::new();
    let mut listing = alloc::vec::Vec::new();
    for (n, ((mut inst, text), d)) in lines.into_iter().zip(deps.iter()).enumerate() {
        crate::sm70sched::apply(&mut inst, d).map_err(Error::Sched)?;
        words.extend_from_slice(&inst);
        listing.push(alloc::format!("{:04x}: {}", n * 16, text));
    }
    Ok(crate::kernels::Kernel { words, registers: highest_gpr + 1 + crate::sm70::RESERVED_GPRS, listing })
}

/// out[i] = alpha * x[i] + y[i] as one FFMA, with i = ctaid.x * block_x + tid.x (a shift by log2 block_x).
/// Registers: R0 holds 4*i, R1 tid, R2:R3 the x address, R6:R7 the y address, R4 x[i]
/// (and then the result), R5 y[i], and R8 alpha's bit pattern. The highest is R8, so the count is 11.
pub fn scale_add(x: u64, y: u64, out: u64, alpha: f32, count: u32, block_x: u32) -> Result<crate::kernels::Kernel, Error> {
    use alloc::format;
    if !block_x.is_power_of_two() { return Err(Error::BlockNotPowerOfTwo { block_x }); }
    if count == 0 { return Err(Error::Empty); }
    check_array("x", x, count)?;
    check_array("y", y, count)?;
    check_array("out", out, count)?;
    let (o, e, fp) = (Error::Ops, Error::Encode, Error::Fp);
    let sh = block_x.trailing_zeros() as u8;
    let ab = alpha.to_bits();
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    l.push((crate::sm70ops::s2r(0, crate::sm70ops::SV_CTAID_X).map_err(o)?, "S2R R0, SR_CTAID.X".into()));
    l.push((crate::sm70ops::s2r(1, crate::sm70ops::SV_TID_X).map_err(o)?, "S2R R1, SR_TID.X".into()));
    l.push((crate::sm70ops::shl_imm(0, 0, sh).map_err(o)?, format!("SHL R0, R0, {sh}")));
    l.push((crate::sm70ops::iadd3(0, 0, 1).map_err(o)?, "IADD3 R0, R0, R1, RZ".into()));
    l.push((crate::sm70ops::shl_imm(0, 0, 2).map_err(o)?, "SHL R0, R0, 2".into()));
    for (lo, dst, addr) in [(2u8, 4u8, x), (6, 5, y)] {
        l.push((crate::sm70::mov_imm(lo, addr as u32).map_err(e)?, format!("MOV R{lo}, {:#x}", addr as u32)));
        l.push((crate::sm70::mov_imm(lo + 1, (addr >> 32) as u32).map_err(e)?, format!("MOV R{}, {:#x}", lo + 1, addr >> 32)));
        l.push((crate::sm70ops::iadd3(lo, lo, 0).map_err(o)?, format!("IADD3 R{lo}, R{lo}, R0, RZ")));
        l.push((crate::sm70ops::load_global_32(dst, lo, 0).map_err(o)?, format!("LDG.E.32 R{dst}, [R{lo}.64]")));
    }
    l.push((crate::sm70::mov_imm(8, ab).map_err(e)?, format!("MOV R8, {ab:#x}")));
    l.push((crate::sm70fp::ffma(4, 8, 4, 5).map_err(fp)?, "FFMA R4, R8, R4, R5".into()));
    l.push((crate::sm70::mov_imm(2, out as u32).map_err(e)?, format!("MOV R2, {:#x}", out as u32)));
    l.push((crate::sm70::mov_imm(3, (out >> 32) as u32).map_err(e)?, format!("MOV R3, {:#x}", out >> 32)));
    l.push((crate::sm70ops::iadd3(2, 2, 0).map_err(o)?, "IADD3 R2, R2, R0, RZ".into()));
    l.push((crate::sm70::nop(), "NOP".into()));
    l.push((crate::sm70::store_global_32(2, 4, 0).map_err(e)?, "STG.E.32 [R2.64], R4".into()));
    l.push((crate::sm70::exit(), "EXIT".into()));
    finish(l, 8)
}

// Section 2: matmul. Uses fully qualified paths so it adds no `use` line that could clash with section 1.

fn mm_check(name: &'static str, address: u64, elems: u32) -> Result<(), Error> {
    let bytes = 4 * u64::from(elems);
    if address % 4 != 0 {
        return Err(Error::Unaligned { name, address });
    }
    if (address & 0xFFFF_FFFF) + bytes > 1 << 32 {
        return Err(Error::ArrayCrosses4GiB { name, address, bytes });
    }
    Ok(())
}

/// C = A * B, 32-bit floats stored row by row, one thread per element of C.
/// - col = ctaid.x * block[0] + tid.x and row = ctaid.y * block[1] + tid.y. Both come from S2R
///   (SR_CTAID.X/Y, SR_TID.X/Y as nak_private.h numbers them) and IMAD with an immediate, so
///   the block sides need not be powers of two.
/// - Registers: R0 col, R1 row, R2:R3 &a[row*k+j], R4:R5 &b[j*n+col], R6 acc (+0.0),
///   R7 a value (and a scratch before the loop), R8 b value, R9 j, R10:R11 &c[row*n+col].
/// - Every address is the high half plus (low half + 4 * index); the low half never carries,
///   which the 4 GiB check makes sure of.
/// - Loop (a do-while, k >= 1): LDG R7; LDG R8; R2 += 4; R4 += 4n; FFMA R6 = R7*R8 + R6;
///   R9 += 1; ISETP.LT.U32 P0 = R9 < k; @P0 BRA back.
/// - The BRA offset counts from the instruction after it (set_rel_offset: target - ip - 4
///   words): 8 instructions back, -128 bytes.
/// - A NOP stands before the store (fact (c)).
/// - The highest GPR is R11, so the register count is 11 + 1 + 2 = 14 (fact (d)).
pub fn matmul(mx: &Matrices, block: [u32; 2]) -> Result<crate::kernels::Kernel, Error> {
    use crate::sm70fp as fp;
    use crate::sm70ops as ops;
    use crate::sm70::{mov_imm, nop, store_global_32, exit};
    let Matrices { a, b, c, m, k, n } = *mx;
    if k == 0 {
        return Err(Error::ZeroK);
    }
    if m == 0 || n == 0 {
        return Err(Error::ZeroDimension { m, n });
    }
    if block[0] == 0 || block[1] == 0 {
        return Err(Error::BlockZero { block });
    }
    let ea = m.checked_mul(k).ok_or(Error::SizeOverflow)?;
    let eb = k.checked_mul(n).ok_or(Error::SizeOverflow)?;
    let ec = m.checked_mul(n).ok_or(Error::SizeOverflow)?;
    mm_check("a", a, ea)?;
    mm_check("b", b, eb)?;
    mm_check("c", c, ec)?;
    // These fit: k*4 <= ea*4 <= 2^32 is checked above; a product of exactly 2^32 wraps,
    // but then the matrix fills its 4 GiB window and the stepped address is never used.
    let (k4, n4) = (k.wrapping_mul(4), n.wrapping_mul(4));
    let (o, e, f) = (Error::Ops, Error::Encode, Error::Fp);
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    let mut p = |i: crate::sm70::Inst, t: alloc::string::String| l.push((i, t));
    p(ops::s2r(0, ops::SV_CTAID_X).map_err(o)?, "S2R R0, SR_CTAID.X".into());
    p(ops::s2r(1, ops::SV_TID_X).map_err(o)?, "S2R R1, SR_TID.X".into());
    p(fp::imad_imm(0, 0, block[0], 1).map_err(f)?, alloc::format!("IMAD R0, R0, {}, R1", block[0]));
    p(ops::s2r(1, fp::SV_CTAID_Y).map_err(o)?, "S2R R1, SR_CTAID.Y".into());
    p(ops::s2r(7, fp::SV_TID_Y).map_err(o)?, "S2R R7, SR_TID.Y".into());
    p(fp::imad_imm(1, 1, block[1], 7).map_err(f)?, alloc::format!("IMAD R1, R1, {}, R7", block[1]));
    p(mov_imm(2, a as u32).map_err(e)?, alloc::format!("MOV R2, {:#x}", a as u32));
    p(fp::imad_imm(2, 1, k4, 2).map_err(f)?, alloc::format!("IMAD R2, R1, {k4}, R2"));
    p(mov_imm(3, hi(a)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(a)));
    p(mov_imm(4, b as u32).map_err(e)?, alloc::format!("MOV R4, {:#x}", b as u32));
    p(fp::imad_imm(4, 0, 4, 4).map_err(f)?, "IMAD R4, R0, 4, R4".into());
    p(mov_imm(5, hi(b)).map_err(e)?, alloc::format!("MOV R5, {:#x}", hi(b)));
    p(mov_imm(10, c as u32).map_err(e)?, alloc::format!("MOV R10, {:#x}", c as u32));
    p(fp::imad_imm(7, 1, n, 0).map_err(f)?, alloc::format!("IMAD R7, R1, {n}, R0"));
    p(fp::imad_imm(10, 7, 4, 10).map_err(f)?, "IMAD R10, R7, 4, R10".into());
    p(mov_imm(11, hi(c)).map_err(e)?, alloc::format!("MOV R11, {:#x}", hi(c)));
    p(mov_imm(6, 0).map_err(e)?, "MOV R6, 0".into());
    p(mov_imm(9, 0).map_err(e)?, "MOV R9, 0".into());
    p(ops::load_global_32(7, 2, 0).map_err(o)?, "LDG.E.32 R7, [R2.64]".into());
    p(ops::load_global_32(8, 4, 0).map_err(o)?, "LDG.E.32 R8, [R4.64]".into());
    p(ops::iadd3_imm(2, 2, 4).map_err(o)?, "IADD3 R2, R2, 4, RZ".into());
    p(ops::iadd3_imm(4, 4, n4).map_err(o)?, alloc::format!("IADD3 R4, R4, {n4}, RZ"));
    p(fp::ffma(6, 7, 8, 6).map_err(f)?, "FFMA R6, R7, R8, R6".into());
    p(ops::iadd3_imm(9, 9, 1).map_err(o)?, "IADD3 R9, R9, 1, RZ".into());
    p(ops::isetp_imm(0, ops::Cmp::Lt, false, 9, k).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R9, {k}"));
    p(ops::bra(-128, Some((0, false))).map_err(o)?, "@P0 BRA 0x0120".into());
    p(nop(), "NOP".into());
    p(store_global_32(10, 6, 0).map_err(e)?, "STG.E.32 [R10.64], R6".into());
    p(exit(), "EXIT".into());
    finish(l, 11)
}
