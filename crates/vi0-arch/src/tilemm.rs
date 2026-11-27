//! C = A * B in 32-bit floats with register tiling: each thread computes a tile of
//! `rows` x `cols` elements of C, so every loaded value is used many times.
//! Successor of `crate::fpmatmul`. Fact (a): every instruction used has run on the card.
//! Fact (b): a NOP stands right before every store. Fact (c): registers = highest GPR + 1 +
//! RESERVED_GPRS. Fact (d): scheduled as `crate::fpmatmul::build`. Fact (e): the host checks C
//! with `crate::fpmatmul::element(.., 1, ..)`. No `use` lines: paths are fully qualified.

/// A thread's tile of C: `rows` 1, 2, 4 or 8; `cols` 4 or 8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile { pub rows: u8, pub cols: u8 }

/// What made the kernel or its launch shape impossible.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Tile { rows: u8, cols: u8 },
    Shape(crate::fpkernels::Error),
    BlockTooLarge { block: [u32; 2] },
    NotMultiple { name: &'static str, size: u32, multiple: u64 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    OffsetTooLarge { field: &'static str, offset: u64 },
    Delay { delay: u8 },
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
    Sched(crate::sm70sched::Error),
    Timed(crate::sm70timed::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Tile { rows, cols } => write!(f, "tile {rows}x{cols}: rows must be 1, 2, 4 or 8 and cols 4 or 8"),
            Error::Shape(e) => write!(f, "matrices: {e}"),
            Error::BlockTooLarge { block } => write!(f, "block {}x{} has more than 1024 threads", block[0], block[1]),
            Error::NotMultiple { name, size, multiple } => write!(f, "{name} = {size} is not a multiple of {multiple}"),
            Error::Unaligned { name, address, align } => write!(f, "array {name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::OffsetTooLarge { field, offset } => write!(f, "{field} offset {offset} bytes does not fit the signed 24-bit field (at most 8388607)"),
            Error::Delay { delay } => write!(f, "delay {delay}: a delay must be 1 to 15"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
            Error::Sched(e) => write!(f, "scheduling word: {e}"),
            Error::Timed(e) => write!(f, "timed scheduling: {e}"),
        }
    }
}

/// Grid [n / (cols * block[0]), m / (rows * block[1]), 1] and block [block[0], block[1], 1].
pub fn grid(mx: &crate::fpkernels::Matrices, tile: Tile, block: [u32; 2]) -> Result<([u32; 3], [u32; 3]), Error> {
    use crate::fpkernels::Error as K;
    if !matches!(tile.rows, 1 | 2 | 4 | 8) || !matches!(tile.cols, 4 | 8) { return Err(Error::Tile { rows: tile.rows, cols: tile.cols }); }
    if mx.m == 0 || mx.n == 0 { return Err(Error::Shape(K::ZeroDimension { m: mx.m, n: mx.n })); }
    if mx.k == 0 { return Err(Error::Shape(K::ZeroK)); }
    if block[0] == 0 || block[1] == 0 { return Err(Error::Shape(K::BlockZero { block })); }
    if u64::from(block[0]) * u64::from(block[1]) > 1024 { return Err(Error::BlockTooLarge { block }); }
    let (sx, sy) = (tile.cols as u64 * block[0] as u64, tile.rows as u64 * block[1] as u64);
    if mx.n as u64 % sx != 0 { return Err(Error::NotMultiple { name: "n", size: mx.n, multiple: sx }); }
    if mx.m as u64 % sy != 0 { return Err(Error::NotMultiple { name: "m", size: mx.m, multiple: sy }); }
    Ok(([(mx.n as u64 / sx) as u32, (mx.m as u64 / sy) as u32, 1], [block[0], block[1], 1]))
}

/// 2 * m * k * n, as `crate::fpmatmul::operations` counts.
pub fn operations(mx: &crate::fpkernels::Matrices) -> u64 {
    2 * mx.m as u64 * mx.k as u64 * mx.n as u64
}

/// Loop body for one j: rows + cols / 4 loads, rows * cols FFMA, 2 pointer steps, counter, ISETP, BRA.
pub fn step_instructions(tile: Tile) -> u32 {
    step_loads(tile) + tile.rows as u32 * tile.cols as u32 + 5
}

/// Loads of one step j: rows 32-bit loads of A and cols / 4 128-bit loads of B.
pub fn step_loads(tile: Tile) -> u32 {
    tile.rows as u32 + tile.cols as u32 / 4
}

/// C = A * B in 32-bit floats with register tiling: each thread computes a tile of
/// `tile.rows` x `tile.cols` elements of C. Laid out as `crate::fpmatmul::build`.
/// - tc = ctaid.x * block[0] + tid.x, tr = ctaid.y * block[1] + tid.y (S2R, IMAD imm);
///   the tile is rows r0 = tr * rows .. r0 + rows, columns c0 = tc * cols .. c0 + cols.
/// - Registers: R0 tc, R1 tr, R2:R3 &a[r0][j], R4:R5 &b[j][c0], R6:R7 &c[r0][c0], R8 j,
///   R9 scratch; a_i = R(12+i) (up to R19), b_c = R(20+c) (up to R27, 128-bit aligned),
///   acc[i][c] = R(28 + i*cols + c) (64 for 8 x 8, up to R91). Highest = 27 + rows*cols,
///   register count = highest + 1 + RESERVED_GPRS (fact c).
/// - One step j: rows LDG.32 (offset 4*k*i), cols/4 LDG.128 (offsets 0, 16), rows*cols FFMA
///   (i in order, c inside), IADD3 A += 4, IADD3 B += 4n, IADD3 j += 1, ISETP.LT.U32, @P0 BRA:
///   `step_instructions` instructions and `step_loads` loads.
/// - After the loop rows*cols STG.E.32 at offset 4*(n*i + c), each with a NOP before it (fact b).
/// - Fact (a): every instruction here has run on the card. Fact (d): scheduled as fpmatmul.
/// - One element's order is the plain sum over j from +0.0, exactly
///   `crate::fpmatmul::element(.., 1, ..)`; the host checks C with it (fact e).
pub fn build(mx: &crate::fpkernels::Matrices, tile: Tile, block: [u32; 2], sched: crate::fpbench::Sched) -> Result<crate::kernels::Kernel, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70fp as fp;
    use crate::sm70ops as ops;
    grid(mx, tile, block)?;
    let crate::fpkernels::Matrices { a, b, c, m, k, n } = *mx;
    if k == 0 { return Err(Error::Shape(crate::fpkernels::Error::ZeroK)); }
    if n % 4 != 0 { return Err(Error::NotMultiple { name: "n4", size: n, multiple: 4 }); }
    let (r, cl) = (tile.rows as u64, tile.cols as u64);
    let (m6, k6, n6) = (m as u64, k as u64, n as u64);
    for (name, address, align, bytes) in [("a", a, 4u64, 4 * m6 * k6), ("b", b, 16, 4 * k6 * n6), ("c", c, 4, 4 * m6 * n6)] {
        if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    let aoff = 4 * k6 * (r - 1);
    if aoff > 0x7F_FFFF { return Err(Error::OffsetTooLarge { field: "a load", offset: aoff }); }
    let coff = 4 * (n6 * (r - 1) + cl - 1);
    if coff > 0x7F_FFFF { return Err(Error::OffsetTooLarge { field: "c store", offset: coff }); }
    if let crate::fpbench::Sched::Serial { delay } = sched {
        if delay < crate::sm70timed::MIN_DELAY || delay > 15 { return Err(Error::Delay { delay }); }
    }
    let (o, e, f, bt) = (Error::Ops, Error::Encode, Error::Fp, Error::Bits);
    let hi = |v: u64| (v >> 32) as u32;
    let (ar, cr) = ((4 * r * k6) as u32, (4 * r * n6) as u32);
    let cs = (4 * cl) as u32;
    let (rows, cols) = (tile.rows, tile.cols);
    let acc = |i: u8, cc: u8| 28 + i * cols + cc;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    let mut p = |i: crate::sm70::Inst, t: alloc::string::String| l.push((i, t));
    p(ops::s2r(0, ops::SV_CTAID_X).map_err(o)?, "S2R R0, SR_CTAID.X".into());
    p(ops::s2r(9, ops::SV_TID_X).map_err(o)?, "S2R R9, SR_TID.X".into());
    p(fp::imad_imm(0, 0, block[0], 9).map_err(f)?, alloc::format!("IMAD R0, R0, {}, R9", block[0]));
    p(ops::s2r(1, fp::SV_CTAID_Y).map_err(o)?, "S2R R1, SR_CTAID.Y".into());
    p(ops::s2r(9, fp::SV_TID_Y).map_err(o)?, "S2R R9, SR_TID.Y".into());
    p(fp::imad_imm(1, 1, block[1], 9).map_err(f)?, alloc::format!("IMAD R1, R1, {}, R9", block[1]));
    p(mov_imm(2, a as u32).map_err(e)?, alloc::format!("MOV R2, {:#x}", a as u32));
    p(fp::imad_imm(2, 1, ar, 2).map_err(f)?, alloc::format!("IMAD R2, R1, {ar}, R2"));
    p(mov_imm(3, hi(a)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(a)));
    p(mov_imm(4, b as u32).map_err(e)?, alloc::format!("MOV R4, {:#x}", b as u32));
    p(fp::imad_imm(4, 0, cs, 4).map_err(f)?, alloc::format!("IMAD R4, R0, {cs}, R4"));
    p(mov_imm(5, hi(b)).map_err(e)?, alloc::format!("MOV R5, {:#x}", hi(b)));
    p(mov_imm(6, c as u32).map_err(e)?, alloc::format!("MOV R6, {:#x}", c as u32));
    p(fp::imad_imm(6, 1, cr, 6).map_err(f)?, alloc::format!("IMAD R6, R1, {cr}, R6"));
    p(fp::imad_imm(6, 0, cs, 6).map_err(f)?, alloc::format!("IMAD R6, R0, {cs}, R6"));
    p(mov_imm(7, hi(c)).map_err(e)?, alloc::format!("MOV R7, {:#x}", hi(c)));
    for i in 0..rows { for cc in 0..cols {
        p(mov_imm(acc(i, cc), 0).map_err(e)?, alloc::format!("MOV R{}, 0", acc(i, cc)));
    } }
    p(mov_imm(8, 0).map_err(e)?, "MOV R8, 0".into());
    for i in 0..rows {
        let off = 4 * k * i as u32;
        p(ops::load_global_32(12 + i, 2, off as i32).map_err(o)?, alloc::format!("LDG.E.32 R{}, [R2.64+{off:#x}]", 12 + i));
    }
    for q in 0..cols / 4 {
        let d = 20 + 4 * q;
        p(crate::sm70bits::load_global(d, 4, 16 * q as i32, 4).map_err(bt)?, alloc::format!("LDG.E.128 R{d}, [R4.64+{:#x}]", 16 * q as u32));
    }
    for i in 0..rows { for cc in 0..cols {
        let (d, x, y) = (acc(i, cc), 12 + i, 20 + cc);
        p(fp::ffma(d, x, y, d).map_err(f)?, alloc::format!("FFMA R{d}, R{x}, R{y}, R{d}"));
    } }
    let n4 = n.wrapping_mul(4);
    p(ops::iadd3_imm(2, 2, 4).map_err(o)?, "IADD3 R2, R2, 4, RZ".into());
    p(ops::iadd3_imm(4, 4, n4).map_err(o)?, alloc::format!("IADD3 R4, R4, {n4}, RZ"));
    p(ops::iadd3_imm(8, 8, 1).map_err(o)?, "IADD3 R8, R8, 1, RZ".into());
    p(ops::isetp_imm(0, ops::Cmp::Lt, false, 8, k).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R8, {k}"));
    let back = -((step_instructions(tile) as i32) * 16);
    p(ops::bra(back, Some((0, false))).map_err(o)?, alloc::format!("@P0 BRA {back}"));
    for i in 0..rows { for cc in 0..cols {
        let off = 4 * (n * i as u32 + cc as u32);
        p(nop(), "NOP".into());
        p(store_global_32(6, acc(i, cc), off as i32).map_err(e)?, alloc::format!("STG.E.32 [R6.64+{off:#x}], R{}", acc(i, cc)));
    } }
    p(exit(), "EXIT".into());
    let mut code: alloc::vec::Vec<crate::sm70::Inst> = l.iter().map(|x| x.0).collect();
    match sched {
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
    let highest = 27 + rows as u32 * cols as u32;
    let words = code.iter().flatten().copied().collect();
    let listing = l.into_iter().enumerate().map(|(i, (_, t))| alloc::format!("{:04x}: {}", i * 16, t)).collect();
    Ok(crate::kernels::Kernel { words, registers: highest + 1 + crate::sm70::RESERVED_GPRS, listing })
}
