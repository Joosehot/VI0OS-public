//! The interleaved ("many roads to Rome") layout and the three kernels on it: `plain`, `booth`
//! and `decode` are `crate::ticketbase::plain`, `crate::ticketmv::build` (Booth) and
//! `crate::ticketbase::decode_bags` with one change: where each thread's data lies.
//! A unit is 16 bytes (four floats of a row, or one bag). Rows go 32 to a tile, lane = row % 32;
//! a tile stores unit 0 of all 32 lanes (512 bytes, lane 0 first), then unit 1, and so on.
//! A warp (32 threads of a tile) then reads 512 unbroken bytes at each step.
//! Fact (a): every instruction these kernels use has run on the RTX 4070 and was right.
//! Fact (b): a NOP stands right before every store (global or shared).
//! Fact (c): registers = highest GPR used + 1 + `crate::sm70::RESERVED_GPRS`.
//! Fact (d): serial schedule, every delay 15, by `crate::ticketbase::finish`.
//! Fact (e): every thread stores at a word of its own; the host can compute any row.

/// Rows in a tile: the threads of one warp.
pub const LANES: u32 = 32;

/// What made a kernel impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Rows { m: u32 },
    BlockX { block_x: u32 },
    Columns { n: u32, multiple: u32 },
    Codebook { needed: u32, given: usize },
    Accumulators { accumulators: u8 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    Bags(crate::bags::Error),
    Base(crate::ticketbase::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Rows { m } => write!(f, "m = {m} rows is not a positive multiple of {LANES}"),
            Error::BlockX { block_x } => write!(f, "block size {block_x} is not a multiple of {LANES} from 32 to 1024"),
            Error::Columns { n, multiple } => write!(f, "n = {n} is not a positive multiple of {multiple}"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but the layout needs exactly {needed}"),
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: must be 1, 2 or 4"),
            Error::Unaligned { name, address, align } => write!(f, "array {name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::Bags(e) => write!(f, "bag layout: {e}"),
            Error::Base(e) => write!(f, "{e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// The number of the 16-byte unit holding unit `k` of row `row` when a row has `units` units:
/// ((row / 32) * units + k) * 32 + row % 32. Its byte offset is 16 times that.
pub fn unit_index(row: u32, k: u32, units: u32) -> u64 {
    ((u64::from(row / LANES) * u64::from(units) + u64::from(k)) * u64::from(LANES)) + u64::from(row % LANES)
}

/// Bags in a row of n weights: n / bag_weights. n must be a positive multiple of 32 and of
/// the bag's weights.
pub fn bag_units(layout: &crate::bags::Layout, n: u32) -> Result<u32, Error> {
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    if n == 0 || n % 32 != 0 { return Err(Error::Columns { n, multiple: 32 }); }
    if n % bw != 0 { return Err(Error::Columns { n, multiple: bw }); }
    Ok(n / bw)
}

fn s1_array(name: &'static str, address: u64, bytes: u64, align: u64) -> Result<(), Error> {
    if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
    if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    Ok(())
}

/// y = W * x with W plain f32, interleaved; x one plain vector all threads share.
/// As `crate::ticketbase::plain`, except W's pointer: R2 = w + (row >> 5) * (n / 4) * 512
/// + (row & 31) * 16, stepping 512 bytes a round. Registers: R0 row, R1 scratch then row >> 5,
/// R7 row & 31, R2:R3 the W pointer, R4:R5 &x[4r], R6 round counter, R8..R11 four weights,
/// R12..R15 four x values, R16..R19 accumulators, R20:R21 &y[row]; count 24 (fact c).
/// The start's 32-bit IMAD cannot overflow: W is checked first to have low half + 4 * m * n
/// <= 2^32, and the start offset is below 4 * m * n. Host check: `crate::bags::row_sum_plain`.
pub fn plain(p: &crate::ticketbase::Product, block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    if p.n == 0 || p.n % 32 != 0 { return Err(Error::Columns { n: p.n, multiple: 32 }); }
    if p.m == 0 || p.m % LANES != 0 { return Err(Error::Rows { m: p.m }); }
    if block_x == 0 || block_x > 1024 || block_x % LANES != 0 { return Err(Error::BlockX { block_x }); }
    s1_array("w", p.w, 4 * u64::from(p.m) * u64::from(p.n), 16)?;
    s1_array("x", p.x, 4 * u64::from(p.n), 16)?;
    s1_array("y", p.y, 4 * u64::from(p.m), 4)?;
    crate::ticketbase::grid(p.m, block_x).map_err(Error::Base)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let hi = |v: u64| (v >> 32) as u32;
    let tile = (p.n / 4) * 512;
    let rounds = p.n / 4;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(Error::Base)?;
    l.push((crate::sm70bits::shr_imm(1, 0, 5, false).map_err(b)?, "SHR.U32 R1, R0, 5".into()));
    l.push((crate::sm70bits::lop_imm(7, 0, 31, crate::sm70bits::Logic::And).map_err(b)?, "LOP3.AND R7, R0, 0x1f".into()));
    l.push((crate::sm70::mov_imm(2, p.w as u32).map_err(e)?, alloc::format!("MOV R2, {:#x}", p.w as u32)));
    l.push((crate::sm70fp::imad_imm(2, 7, 16, 2).map_err(f)?, "IMAD R2, R7, 16, R2".into()));
    l.push((crate::sm70fp::imad_imm(2, 1, tile, 2).map_err(f)?, alloc::format!("IMAD R2, R1, {tile}, R2")));
    l.push((crate::sm70::mov_imm(3, hi(p.w)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(p.w))));
    l.push((crate::sm70::mov_imm(4, p.x as u32).map_err(e)?, alloc::format!("MOV R4, {:#x}", p.x as u32)));
    l.push((crate::sm70::mov_imm(5, hi(p.x)).map_err(e)?, alloc::format!("MOV R5, {:#x}", hi(p.x))));
    l.push((crate::sm70::mov_imm(6, 0).map_err(e)?, "MOV R6, 0".into()));
    for a in 0..accumulators {
        l.push((crate::sm70::mov_imm(16 + a, 0).map_err(e)?, alloc::format!("MOV R{}, 0", 16 + a)));
    }
    l.push((crate::sm70bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    l.push((crate::sm70bits::load_global(12, 4, 0, 4).map_err(b)?, "LDG.E.128 R12, [R4.64]".into()));
    l.push((crate::sm70ops::iadd3_imm(2, 2, 512).map_err(o)?, "IADD3 R2, R2, 512, RZ".into()));
    l.push((crate::sm70ops::iadd3_imm(4, 4, 16).map_err(o)?, "IADD3 R4, R4, 16, RZ".into()));
    for j in 0..4u8 {
        let acc = 16 + j % accumulators;
        l.push((crate::sm70fp::ffma(acc, 8 + j, 12 + j, acc).map_err(f)?, alloc::format!("FFMA R{acc}, R{}, R{}, R{acc}", 8 + j, 12 + j)));
    }
    l.push((crate::sm70ops::iadd3_imm(6, 6, 1).map_err(o)?, "IADD3 R6, R6, 1, RZ".into()));
    l.push((crate::sm70ops::isetp_imm(0, crate::sm70ops::Cmp::Lt, false, 6, rounds).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R6, {rounds}")));
    l.push((crate::sm70ops::bra(-176, Some((0, false))).map_err(o)?, "@P0 BRA -176".into()));
    let mut add = |d: u8, a: u8, c: u8| -> Result<(), Error> {
        l.push((crate::sm70fp::fadd(d, a, c).map_err(Error::Fp)?, alloc::format!("FADD R{d}, R{a}, R{c}")));
        Ok(())
    };
    if accumulators >= 2 { add(16, 16, 17)?; }
    if accumulators == 4 { add(18, 18, 19)?; add(16, 16, 18)?; }
    l.push((crate::sm70::mov_imm(20, p.y as u32).map_err(e)?, alloc::format!("MOV R20, {:#x}", p.y as u32)));
    l.push((crate::sm70fp::imad_imm(20, 0, 4, 20).map_err(f)?, "IMAD R20, R0, 4, R20".into()));
    l.push((crate::sm70::mov_imm(21, hi(p.y)).map_err(e)?, alloc::format!("MOV R21, {:#x}", hi(p.y))));
    l.push((crate::sm70::nop(), "NOP".into()));
    l.push((crate::sm70::store_global_32(20, 16, 0).map_err(e)?, "STG.E.32 [R20.64], R16".into()));
    l.push((crate::sm70::exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 21, 0).map_err(Error::Base)
}

/// y = W * x with W as interleaved bags (way 4a, Booth): `crate::ticketmv::build` with
/// `Way::Booth`, except that the thread's bag pointer starts at
/// w + (row / 32) * bag_units * 512 + (row % 32) * 16 and steps 512 bytes a bag, so a warp
/// reads 512 unbroken bytes at each step.
/// Registers: R0 row, R1 bag counter (scratch in row_index), R2:R3 the bag address,
/// R4:R5 the address of x for the bag, R6:R7 the y address, R8..R11 the bag, R12..R15
/// accumulators, R16 4 * ticket (and start scratch row / 32), R17 the looked-up value (and
/// start scratch row % 32), R24.. the bag's x values (32 or 64): count 24 + bag_weights + 2.
/// The start's IMAD (row / 32) * bag_units * 512 fits 32 bits because W's low half plus its
/// m * bag_units * 16 bytes is checked to stay within 32 bits first.
/// Fact (a): every instruction used here has run on the card and was right. Fact (b): a NOP
/// before every store. Fact (c), (d): by `crate::ticketbase::finish`. Fact (e): the thread
/// stores y[row] only; check it with `crate::bags::row_sum` over the row's bags (`unit_index`).
pub fn booth(layout: &crate::bags::Layout, p: &crate::ticketbase::Product, codebook: &[f32], block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32};
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp as fp;
    use crate::sm70ops::{self as ops, Cmp};
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    if codebook.len() != lv as usize { return Err(Error::Codebook { needed: lv, given: codebook.len() }); }
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    let bu = bag_units(layout, p.n)?;
    if p.m == 0 || p.m % LANES != 0 { return Err(Error::Rows { m: p.m }); }
    if block_x == 0 || block_x > 1024 || block_x % LANES != 0 { return Err(Error::BlockX { block_x }); }
    for (name, address, align, bytes) in [
        ("w", p.w, 16u64, u64::from(p.m) * u64::from(bu) * 16),
        ("x", p.x, 16, 4 * u64::from(p.n)),
        ("y", p.y, 4, 4 * u64::from(p.m)),
    ] {
        if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    crate::ticketbase::grid(p.m, block_x).map_err(Error::Base)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let lo = |v: u64| v as u32;
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(Error::Base)?;
    for (v, c) in codebook.iter().enumerate() {
        let cb = c.to_bits();
        l.push((mov_imm(16, cb).map_err(e)?, alloc::format!("MOV R16, {cb:#x}")));
        l.push((nop(), "NOP".into()));
        l.push((bits::store_shared_32(None, 16, 4 * v as i32).map_err(b)?, alloc::format!("STS.32 [RZ+{:#x}], R16", 4 * v)));
    }
    let tile = bu.wrapping_mul(512);
    l.push((mov_imm(2, lo(p.w)).map_err(e)?, alloc::format!("MOV R2, {:#x}", lo(p.w))));
    l.push((bits::lop_imm(17, 0, LANES - 1, Logic::And).map_err(b)?, "LOP3.AND R17, R0, 0x1f".into()));
    l.push((fp::imad_imm(2, 17, 16, 2).map_err(f)?, "IMAD R2, R17, 16, R2".into()));
    l.push((bits::shr_imm(16, 0, 5, false).map_err(b)?, "SHR.U32 R16, R0, 5".into()));
    l.push((fp::imad_imm(2, 16, tile, 2).map_err(f)?, alloc::format!("IMAD R2, R16, {tile}, R2")));
    l.push((mov_imm(3, hi(p.w)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(p.w))));
    l.push((mov_imm(4, lo(p.x)).map_err(e)?, alloc::format!("MOV R4, {:#x}", lo(p.x))));
    l.push((mov_imm(5, hi(p.x)).map_err(e)?, alloc::format!("MOV R5, {:#x}", hi(p.x))));
    for a in 0..accumulators {
        l.push((mov_imm(12 + a, 0).map_err(e)?, alloc::format!("MOV R{}, 0", 12 + a)));
    }
    l.push((mov_imm(1, 0).map_err(e)?, "MOV R1, 0".into()));
    let start = l.len();
    l.push((bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    for q in 0..bw / 4 {
        let d = 24 + 4 * q as u8;
        l.push((bits::load_global(d, 4, 16 * q as i32, 4).map_err(b)?, alloc::format!("LDG.E.128 R{d}, [R4.64+{:#x}]", 16 * q)));
    }
    let tb = layout.ticket_bits as u32;
    let mask = 4 * (lv - 1);
    for j in 0..bw {
        let (wd, s) = (8 + (j * tb / 32) as u8, j * tb % 32);
        let acc = 12 + (j % accumulators as u32) as u8;
        let xr = 24 + j as u8;
        if s == 0 {
            l.push((ops::shl_imm(16, wd, 2).map_err(o)?, alloc::format!("SHL R16, R{wd}, 2")));
        } else {
            l.push((bits::shr_imm(16, wd, (s - 2) as u8, false).map_err(b)?, alloc::format!("SHR.U32 R16, R{wd}, {}", s - 2)));
        }
        l.push((bits::lop_imm(16, 16, mask, Logic::And).map_err(b)?, alloc::format!("LOP3.AND R16, R16, {mask:#x}")));
        l.push((bits::load_shared_32(17, Some(16), 0).map_err(b)?, "LDS.32 R17, [R16]".into()));
        l.push((fp::ffma(acc, 17, xr, acc).map_err(f)?, alloc::format!("FFMA R{acc}, R17, R{xr}, R{acc}")));
    }
    l.push((ops::iadd3_imm(2, 2, 512).map_err(o)?, "IADD3 R2, R2, 512, RZ".into()));
    l.push((ops::iadd3_imm(4, 4, 4 * bw).map_err(o)?, alloc::format!("IADD3 R4, R4, {}, RZ", 4 * bw)));
    l.push((ops::iadd3_imm(1, 1, 1).map_err(o)?, "IADD3 R1, R1, 1, RZ".into()));
    l.push((ops::isetp_imm(0, Cmp::Lt, false, 1, bu).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R1, {bu}")));
    let back = -(((l.len() + 1 - start) * 16) as i32);
    l.push((ops::bra(back, Some((0, false))).map_err(o)?, alloc::format!("@P0 BRA {:#06x}", start * 16)));
    if accumulators >= 2 { l.push((fp::fadd(12, 12, 13).map_err(f)?, "FADD R12, R12, R13".into())); }
    if accumulators == 4 {
        l.push((fp::fadd(14, 14, 15).map_err(f)?, "FADD R14, R14, R15".into()));
        l.push((fp::fadd(12, 12, 14).map_err(f)?, "FADD R12, R12, R14".into()));
    }
    l.push((mov_imm(6, lo(p.y)).map_err(e)?, alloc::format!("MOV R6, {:#x}", lo(p.y))));
    l.push((fp::imad_imm(6, 0, 4, 6).map_err(f)?, "IMAD R6, R0, 4, R6".into()));
    l.push((mov_imm(7, hi(p.y)).map_err(e)?, alloc::format!("MOV R7, {:#x}", hi(p.y))));
    l.push((nop(), "NOP".into()));
    l.push((store_global_32(6, 12, 0).map_err(e)?, "STG.E.32 [R6.64], R12".into()));
    l.push((exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 24 + bw - 1, 4 * lv).map_err(Error::Base)
}

/// Writes the plain f32 weights that the interleaved bags stand for, in the interleaved plain
/// layout, so `plain` can run on the very same matrix. There is one thread per bag unit: thread
/// u of m * bag_units threads (launch `crate::ticketbase::grid(m * bag_units, block_x)`, with
/// block_x from 1 to 1024). It loads unit u (bags + 16 * u) with one 128-bit load. That unit is
/// bag k of a row, so its plain 16-byte units start at
/// out + (u / 32) * (bag_weights / 4) * 512 + (u % 32) * 16, and weight p goes to
/// that address + (p / 4) * 512 + (p % 4) * 4.
/// The lookup is that of `crate::ticketbase::decode_bags`: the codebook goes into shared memory
/// first (value v at 4 * v), then each ticket becomes 4 * ticket by a shift and an AND, followed
/// by an LDS. The code is straight and unrolled.
/// Registers: R0 u, R1 scratch (tid, then u % 32, then u / 32), R2:R3 the bag address, R4..R7
/// the bag, R8:R9 the output address, R10 a codebook value, R11 4 * ticket, R12 the value.
/// Fact (c): the count is 12 + 1 + 2 = 15.
/// Fact (a): every instruction used has run on the card.
/// Fact (b): a NOP stands before every store.
/// Fact (d): serial schedule, delay 15, by `crate::ticketbase::finish`.
/// Fact (e): every thread stores its own words.
/// The 32-bit start products cannot overflow: the arrays are checked first, so that low half
/// + bytes <= 2^32, and the high halves never carry.
pub fn decode(layout: &crate::bags::Layout, bags: u64, out: u64, m: u32, n: u32, codebook: &[f32], block_x: u32) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70::{mov_imm, nop, store_global_32, exit};
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    if codebook.len() != lv as usize { return Err(Error::Codebook { needed: lv, given: codebook.len() }); }
    if n == 0 || n % 32 != 0 { return Err(Error::Columns { n, multiple: 32 }); }
    if n % bw != 0 { return Err(Error::Columns { n, multiple: bw }); }
    if m == 0 || m % 32 != 0 { return Err(Error::Rows { m }); }
    let bu = n / bw;
    let count = u64::from(m) * u64::from(bu);
    for (name, address, bytes) in [("bags", bags, 16 * count), ("out", out, 4 * u64::from(m) * u64::from(n))] {
        if address % 16 != 0 { return Err(Error::Unaligned { name, address, align: 16 }); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    crate::ticketbase::grid(count as u32, block_x).map_err(Error::Base)?;
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(Error::Base)?;
    l.push((mov_imm(2, bags as u32).map_err(e)?, alloc::format!("MOV R2, {:#x}", bags as u32)));
    l.push((crate::sm70fp::imad_imm(2, 0, 16, 2).map_err(f)?, "IMAD R2, R0, 16, R2".into()));
    l.push((mov_imm(3, hi(bags)).map_err(e)?, alloc::format!("MOV R3, {:#x}", hi(bags))));
    l.push((bits::load_global(4, 2, 0, 4).map_err(b)?, "LDG.E.128 R4, [R2.64]".into()));
    let step = (bw / 4) * 512;
    l.push((mov_imm(8, out as u32).map_err(e)?, alloc::format!("MOV R8, {:#x}", out as u32)));
    l.push((bits::lop_imm(1, 0, 31, Logic::And).map_err(b)?, "LOP3.AND R1, R0, 0x1f".into()));
    l.push((crate::sm70fp::imad_imm(8, 1, 16, 8).map_err(f)?, "IMAD R8, R1, 16, R8".into()));
    l.push((bits::shr_imm(1, 0, 5, false).map_err(b)?, "SHR.U32 R1, R0, 5".into()));
    l.push((crate::sm70fp::imad_imm(8, 1, step, 8).map_err(f)?, alloc::format!("IMAD R8, R1, {step}, R8")));
    l.push((mov_imm(9, hi(out)).map_err(e)?, alloc::format!("MOV R9, {:#x}", hi(out))));
    for (v, c) in codebook.iter().enumerate() {
        let cb = c.to_bits();
        l.push((mov_imm(10, cb).map_err(e)?, alloc::format!("MOV R10, {cb:#x}")));
        l.push((nop(), "NOP".into()));
        l.push((bits::store_shared_32(None, 10, 4 * v as i32).map_err(b)?, alloc::format!("STS.32 [RZ+{:#x}], R10", 4 * v)));
    }
    let mask = (lv - 1) << 2;
    for p in 0..bw {
        let (w, s) = crate::bags::place(layout, p).map_err(Error::Bags)?;
        let r = 4 + w as u8;
        if s == 0 {
            l.push((crate::sm70ops::shl_imm(11, r, 2).map_err(o)?, alloc::format!("SHL R11, R{r}, 2")));
        } else {
            let sh = (s - 2) as u8;
            l.push((bits::shr_imm(11, r, sh, false).map_err(b)?, alloc::format!("SHR.U32 R11, R{r}, {sh}")));
        }
        l.push((bits::lop_imm(11, 11, mask, Logic::And).map_err(b)?, alloc::format!("LOP3.AND R11, R11, {mask:#x}")));
        l.push((bits::load_shared_32(12, Some(11), 0).map_err(b)?, "LDS.32 R12, [R11]".into()));
        l.push((nop(), "NOP".into()));
        let off = (p / 4 * 512 + p % 4 * 4) as i32;
        l.push((store_global_32(8, 12, off).map_err(e)?, alloc::format!("STG.E.32 [R8.64+{off:#x}], R12")));
    }
    l.push((exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 12, 4 * lv).map_err(Error::Base)
}
