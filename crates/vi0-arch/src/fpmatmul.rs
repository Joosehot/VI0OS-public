//! C = A * B in 32-bit floats, built for speed: `accumulators` independent FFMA chains a round.
//! Laid out as `crate::fpkernels::matmul` (same row, column and address formulas, row by row).
//! A placement whose low address half plus its size passes 32 bits is refused, never carried.
//! The kernel has no `row < m` / `col < n` guard: `build` only accepts a block that divides
//! n (block[0]) and m (block[1]) exactly and has at most 1024 threads.
//! Fact (a): FADD, used to sum 2 or 4 accumulators, has not run on the card yet.
//! Fact (d): a wrong scheduling word gives a wrong result, so check C with `element`.
//! No `use` lines: every path is fully qualified so this section cannot clash with the other.

/// How the kernel is scheduled and how many accumulators (1, 2 or 4) it uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning { pub sched: crate::fpbench::Sched, pub accumulators: u8 }

/// What made the kernel impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Accumulators { accumulators: u8 },
    KNotMultiple { k: u32, accumulators: u8 },
    BlockNotDividing { m: u32, n: u32, block: [u32; 2] },
    BlockTooLarge { block: [u32; 2] },
    OffsetTooLarge { offset: u64 },
    Delay { delay: u8 },
    Shape(crate::fpkernels::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Sched(crate::sm70sched::Error),
    Timed(crate::sm70timed::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: only 1, 2 or 4"),
            Error::KNotMultiple { k, accumulators } => write!(f, "k = {k} is not a multiple of {accumulators} accumulators"),
            Error::BlockNotDividing { m, n, block } => write!(f, "block {}x{} does not divide n = {n} (by x) and m = {m} (by y) exactly; the kernel has no bounds guard", block[0], block[1]),
            Error::BlockTooLarge { block } => write!(f, "block {}x{} has more than 1024 threads", block[0], block[1]),
            Error::OffsetTooLarge { offset } => write!(f, "load offset {offset} bytes does not fit the signed 24-bit field (at most 8388607)"),
            Error::Delay { delay } => write!(f, "delay {delay}: a delay must be 1 to 15"),
            Error::Shape(e) => write!(f, "matrices: {e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
            Error::Timed(e) => write!(f, "timed scheduling: {e}"),
        }
    }
}

/// C[row][col] in the kernel's exact order: acc_t starts at +0.0, round r does
/// acc_t = fma(a(row*k + j), b(j*n + col), acc_t) with j = u*r + t; then with 2,
/// acc0 + acc1; with 4, (acc0 + acc1) + (acc2 + acc3).
pub fn element(a: &dyn Fn(u64) -> f32, b: &dyn Fn(u64) -> f32, k: u32, n: u32, row: u32, col: u32, accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> f32 {
    let u = accumulators.clamp(1, 4) as u64;
    let mut acc = [0.0f32; 4];
    for j in 0..k as u64 {
        let t = (j % u) as usize;
        acc[t] = fma(a(row as u64 * k as u64 + j), b(j * n as u64 + col as u64), acc[t]);
    }
    match u {
        1 => acc[0],
        2 => acc[0] + acc[1],
        _ => (acc[0] + acc[1]) + (acc[2] + acc[3]),
    }
}

/// Floating-point operations of the product: 2 * m * k * n (the final FADDs are not counted).
pub fn operations(mx: &crate::fpkernels::Matrices) -> u64 {
    2 * mx.m as u64 * mx.k as u64 * mx.n as u64
}

/// C = A * B for speed, one thread an element of C, laid out as `crate::fpkernels::matmul`.
/// - Registers: R0 col, R1 row, R2:R3 the A address, R4:R5 the B address, R6 acc0, R7 a0,
///   R8 b0, R9 j, R10:R11 the C address; for t >= 1, acc t is R(9+3t), a t is R(10+3t),
///   and b t is R(11+3t). The count is the highest + 1 + 2 (fact (c)): 14, 17, 23 for u = 1, 2, 4.
/// - Each round loads u elements of A (offsets 4t) and u of B (offsets 4n*t). It then steps
///   both addresses once, does u FFMAs, adds u to j, and branches back while j < k.
/// - After the loop the accumulators are summed by FADD: with 2, acc0 + acc1; with 4,
///   (acc0 + acc1) + (acc2 + acc3). Fact (a): FADD has NOT run on the card yet.
/// - A NOP stands before the store (fact (b)). The result is the only check (fact (d)).
/// - Placements are refused, never carried: the low half of each base plus its size in bytes
///   must not pass 32 bits.
/// - The kernel has no `row < m` / `col < n` guard, so the block must divide n (block[0]) and
///   m (block[1]) exactly (else `BlockNotDividing`) and have at most 1024 threads
///   (else `BlockTooLarge`).
pub fn build(mx: &crate::fpkernels::Matrices, block: [u32; 2], tuning: &Tuning) -> Result<crate::kernels::Kernel, Error> {
    use crate::fpkernels::Error as K;
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70fp as fp;
    use crate::sm70ops as ops;
    let u = tuning.accumulators;
    if !matches!(u, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators: u }); }
    let crate::fpkernels::Matrices { a, b, c, m, k, n } = *mx;
    let sh = Error::Shape;
    if k == 0 { return Err(sh(K::ZeroK)); }
    if m == 0 || n == 0 { return Err(sh(K::ZeroDimension { m, n })); }
    if block[0] == 0 || block[1] == 0 { return Err(sh(K::BlockZero { block })); }
    if u64::from(block[0]) * u64::from(block[1]) > 1024 { return Err(Error::BlockTooLarge { block }); }
    if n % block[0] != 0 || m % block[1] != 0 { return Err(Error::BlockNotDividing { m, n, block }); }
    let ea = m.checked_mul(k).ok_or(sh(K::SizeOverflow))?;
    let eb = k.checked_mul(n).ok_or(sh(K::SizeOverflow))?;
    let ec = m.checked_mul(n).ok_or(sh(K::SizeOverflow))?;
    for (name, address, elems) in [("a", a, ea), ("b", b, eb), ("c", c, ec)] {
        let bytes = 4 * u64::from(elems);
        if address % 4 != 0 { return Err(sh(K::Unaligned { name, address })); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(sh(K::ArrayCrosses4GiB { name, address, bytes })); }
    }
    if k % u as u32 != 0 { return Err(Error::KNotMultiple { k, accumulators: u }); }
    if let crate::fpbench::Sched::Serial { delay } = tuning.sched {
        if delay < crate::sm70timed::MIN_DELAY || delay > 15 { return Err(Error::Delay { delay }); }
    }
    let boff = 4 * u64::from(n) * (u as u64 - 1);
    if boff > 0x7F_FFFF { return Err(Error::OffsetTooLarge { offset: boff }); }
    let acc = |t: u8| if t == 0 { 6 } else { 9 + 3 * t };
    let av = |t: u8| if t == 0 { 7 } else { 10 + 3 * t };
    let bv = |t: u8| if t == 0 { 8 } else { 11 + 3 * t };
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
    for t in 0..u {
        p(mov_imm(acc(t), 0).map_err(e)?, alloc::format!("MOV R{}, 0", acc(t)));
    }
    p(mov_imm(9, 0).map_err(e)?, "MOV R9, 0".into());
    for t in 0..u {
        p(ops::load_global_32(av(t), 2, 4 * t as i32).map_err(o)?, alloc::format!("LDG.E.32 R{}, [R2.64+{}]", av(t), 4 * t as u32));
    }
    for t in 0..u {
        let off = (4 * u64::from(n) * t as u64) as i32;
        p(ops::load_global_32(bv(t), 4, off).map_err(o)?, alloc::format!("LDG.E.32 R{}, [R4.64+{off}]", bv(t)));
    }
    let (sa, sb) = (4 * u as u32, n4.wrapping_mul(u as u32));
    p(ops::iadd3_imm(2, 2, sa).map_err(o)?, alloc::format!("IADD3 R2, R2, {sa}, RZ"));
    p(ops::iadd3_imm(4, 4, sb).map_err(o)?, alloc::format!("IADD3 R4, R4, {sb}, RZ"));
    for t in 0..u {
        let (r, x, y) = (acc(t), av(t), bv(t));
        p(fp::ffma(r, x, y, r).map_err(f)?, alloc::format!("FFMA R{r}, R{x}, R{y}, R{r}"));
    }
    p(ops::iadd3_imm(9, 9, u as u32).map_err(o)?, alloc::format!("IADD3 R9, R9, {u}, RZ"));
    p(ops::isetp_imm(0, ops::Cmp::Lt, false, 9, k).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R9, {k}"));
    let back = -((3 * u as i32 + 5) * 16);
    p(ops::bra(back, Some((0, false))).map_err(o)?, alloc::format!("@P0 BRA {back}"));
    let sums: &[(u8, u8)] = match u { 2 => &[(6, 12)], 4 => &[(6, 12), (15, 18), (6, 15)], _ => &[] };
    for &(d, s) in sums {
        p(fp::fadd(d, d, s).map_err(f)?, alloc::format!("FADD R{d}, R{d}, R{s}"));
    }
    p(nop(), "NOP".into());
    p(store_global_32(10, 6, 0).map_err(e)?, "STG.E.32 [R10.64], R6".into());
    p(exit(), "EXIT".into());
    let mut code: alloc::vec::Vec<crate::sm70::Inst> = l.iter().map(|x| x.0).collect();
    match tuning.sched {
        crate::fpbench::Sched::Serial { delay } => {
            let kinds = code.iter()
                .map(|i| fp::kind_of(i).ok_or(Error::Timed(crate::sm70timed::Error::UnknownOpcode { opcode: i[0] & 0xFFF })))
                .collect::<Result<alloc::vec::Vec<crate::sm70sched::Kind>, Error>>()?;
            for (inst, mut d) in code.iter_mut().zip(crate::sm70sched::serial(&kinds)) {
                d.delay = delay;
                crate::sm70sched::apply(inst, &d).map_err(Error::Sched)?;
            }
        }
        crate::fpbench::Sched::Timed => crate::sm70timed::apply(&mut code).map_err(Error::Timed)?,
    }
    let highest = if u == 1 { 11 } else { bv(u - 1) as u32 };
    let words = code.iter().flatten().copied().collect();
    let listing = l.into_iter().enumerate().map(|(i, (_, t))| alloc::format!("{:04x}: {}", i * 16, t)).collect();
    Ok(crate::kernels::Kernel { words, registers: highest + 1 + crate::sm70::RESERVED_GPRS, listing })
}
