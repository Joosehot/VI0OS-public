//! Way 4c, "never swap at all" (LUT-GEMM): a table of x[j] * codebook[v] is made first, then
//! the product is table lookups and FADDs only. Facts (b)-(e) apply as in `crate::ticketbase`.

/// What made a table, a kernel or a launch shape impossible.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Base(crate::ticketbase::Error),
    Bags(crate::bags::Error),
    Codebook { needed: u32, given: usize },
    NotMultiple { n: u32, bag_weights: u32 },
    Accumulators { accumulators: u8 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    Empty,
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Base(e) => write!(f, "kernel frame: {e}"),
            Error::Bags(e) => write!(f, "bag layout: {e}"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but the layout needs exactly {needed}"),
            Error::NotMultiple { n, bag_weights } => write!(f, "n {n} is not a positive multiple of the bag's {bag_weights} weights"),
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: only 1, 2 or 4"),
            Error::Unaligned { name, address, align } => write!(f, "array {name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::Empty => write!(f, "n or m is 0: at least one element is needed"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// The table's size in 32-bit words: n * levels (0 for a layout that is not 2 or 4 bits).
pub fn table_words(layout: &crate::bags::Layout, n: u32) -> u64 {
    crate::bags::levels(layout).map_or(0, |l| n as u64 * l as u64)
}

/// What make_table then build give for one row, in their order: each product
/// x[j] * codebook[ticket j] is rounded on its own by `mul` (the table entry), then added by
/// `add` into accumulator j mod accumulators (each from +0.0); the sums are acc0;
/// acc0 + acc1; (acc0 + acc1) + (acc2 + acc3). This differs in the last bits from
/// `crate::bags::row_sum`, where multiply and add are fused. A bad layout, too few words,
/// a short codebook or a short x gives 0.0.
pub fn row_sum(layout: &crate::bags::Layout, row_bags: &[u32], n: u32, codebook: &[f32], x: &[f32], accumulators: u8, mul: &dyn Fn(f32, f32) -> f32, add: &dyn Fn(f32, f32) -> f32) -> f32 {
    let t = match crate::bags::unpack(layout, row_bags, n as usize) { Ok(t) => t, Err(_) => return 0.0 };
    let lv = crate::bags::levels(layout).unwrap_or(0) as usize;
    if codebook.len() < lv || x.len() < n as usize { return 0.0; }
    let k = if matches!(accumulators, 2 | 4) { accumulators as usize } else { 1 };
    let mut acc = [0.0f32; 4];
    for (j, &tk) in t.iter().enumerate() {
        acc[j % k] = add(acc[j % k], mul(x[j], codebook[tk as usize]));
    }
    match k { 1 => acc[0], 2 => add(acc[0], acc[1]), _ => add(add(acc[0], acc[1]), add(acc[2], acc[3])) }
}

/// Instructions of build's loop body for one bag: 5 * bag_weights + 5 (one LDG.128, then per
/// ticket shift + AND + IADD3 + LDG + FADD, then the bag step, the table step, compare, BRA):
/// 325 for 2-bit, 165 for 4-bit; 0 for a bad layout.
pub fn bag_instructions(layout: &crate::bags::Layout) -> u32 {
    crate::bags::bag_weights(layout).map_or(0, |bw| 5 * bw + 5)
}

/// The table kernel: one thread an element j of x (n threads, n a multiple of block_x).
/// Thread j loads x[j] and, for every v, stores x[j] * codebook[v] (plain FMUL, nearest even)
/// at table + 4 * (j * levels + v). Straight unrolled code, a NOP before every store (fact (b)).
/// Registers: R0 j, R1 scratch, R2:R3 &x[j], R4 x[j], R5 codebook[v] (by MOV of its bits),
/// R6:R7 &table[j * levels], R8 the product. Highest R8: count 8 + 1 + 2 = 11 (fact (c)).
/// Not yet run on the card: FMUL (fact (a)). Check every entry against x[j] * codebook[v].
pub fn make_table(layout: &crate::bags::Layout, x: u64, table: u64, n: u32, codebook: &[f32], block_x: u32) -> Result<crate::ticketbase::Built, Error> {
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    if codebook.len() != lv as usize { return Err(Error::Codebook { needed: lv, given: codebook.len() }); }
    if n == 0 { return Err(Error::Empty); }
    crate::ticketbase::grid(n, block_x).map_err(Error::Base)?;
    for (name, address, bytes) in [("x", x, 4 * n as u64), ("table", table, 4 * n as u64 * lv as u64)] {
        if address % 4 != 0 { return Err(Error::Unaligned { name, address, align: 4 }); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    let (e, o, f) = (Error::Encode, Error::Ops, Error::Fp);
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(Error::Base)?;
    let (xl, xh, tl, th) = (x as u32, (x >> 32) as u32, table as u32, (table >> 32) as u32);
    l.push((crate::sm70::mov_imm(2, xl).map_err(e)?, alloc::format!("MOV R2, {xl:#x}")));
    l.push((crate::sm70fp::imad_imm(2, 0, 4, 2).map_err(f)?, "IMAD R2, R0, 4, R2".into()));
    l.push((crate::sm70::mov_imm(3, xh).map_err(e)?, alloc::format!("MOV R3, {xh:#x}")));
    l.push((crate::sm70ops::load_global_32(4, 2, 0).map_err(o)?, "LDG.E.32 R4, [R2.64]".into()));
    l.push((crate::sm70::mov_imm(6, tl).map_err(e)?, alloc::format!("MOV R6, {tl:#x}")));
    l.push((crate::sm70fp::imad_imm(6, 0, 4 * lv, 6).map_err(f)?, alloc::format!("IMAD R6, R0, {}, R6", 4 * lv)));
    l.push((crate::sm70::mov_imm(7, th).map_err(e)?, alloc::format!("MOV R7, {th:#x}")));
    for (v, c) in codebook.iter().enumerate() {
        let b = c.to_bits();
        let off = 4 * v as i32;
        l.push((crate::sm70::mov_imm(5, b).map_err(e)?, alloc::format!("MOV R5, {b:#x}")));
        l.push((crate::sm70fp::fmul(8, 4, 5).map_err(f)?, "FMUL R8, R4, R5".into()));
        l.push((crate::sm70::nop(), "NOP".into()));
        l.push((crate::sm70::store_global_32(6, 8, off).map_err(e)?, alloc::format!("STG.E.32 [R6.64+{off:#x}], R8")));
    }
    l.push((crate::sm70::exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 8, 0).map_err(Error::Base)
}

// Section 3: build. Fully qualified paths only, so no `use` line clashes with the other sections.

/// y[row] = sum over j of table[j * levels + ticket j], with W as bags (way 4c, LUT-GEMM).
/// The table is made first by `make_table`. This kernel has no multiply and no codebook.
/// Registers: R0 row, R1 the ticket as 4 * ticket, R2:R3 the bag pointer of the row,
/// R4:R5 the table pointer for the bag's first weight, R6:R7 the entry's address pair,
/// R8..R11 the bag, R12 the entry, R13.. the accumulators (1, 2 or 4).
/// One ticket takes 5 instructions: SHR (or SHL by 2 for a word's ticket 0), AND, IADD3, LDG with
/// offset 4 * levels * place, FADD. The loop for one bag is 1 + 5 * bag_weights + 4 (pointer steps,
/// ISETP on the table pointer, BRA). Fact (d): serial schedule, delay 15 (`finish`).
/// Fact (b): a NOP before the store. Fact (e): each thread stores at y + 4 * row.
/// The table must end below a 4 GiB boundary (not at it), so the loop's end (low 32 bits of
/// table + table bytes) is never 0.
pub fn build(layout: &crate::bags::Layout, p: &crate::ticketbase::Product, table: u64, block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    use crate::{sm70, sm70bits as bits, sm70fp as fp, sm70ops as ops};
    use alloc::format;
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    let tb = layout.ticket_bits as u32;
    if !matches!(accumulators, 1 | 2 | 4) { return Err(Error::Accumulators { accumulators }); }
    if p.n == 0 || p.m == 0 { return Err(Error::Empty); }
    if p.n % bw != 0 { return Err(Error::NotMultiple { n: p.n, bag_weights: bw }); }
    crate::ticketbase::grid(p.m, block_x).map_err(Error::Base)?;
    let rw = crate::bags::row_words(layout, p.n).map_err(Error::Bags)?;
    let tbytes = 4 * table_words(layout, p.n);
    for (name, address, align, bytes, strict) in [
        ("w", p.w, 16u64, 4 * p.m as u64 * rw as u64, false),
        ("y", p.y, 4, 4 * p.m as u64, false),
        ("table", table, 4, tbytes, true),
    ] {
        if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
        let last = (address & 0xFFFF_FFFF) + bytes;
        if last > 1 << 32 || (strict && last >= 1 << 32) { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    let (e, o, f, b) = (Error::Encode, Error::Ops, Error::Fp, Error::Bits);
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: alloc::vec::Vec<(crate::sm70::Inst, alloc::string::String)> = alloc::vec::Vec::new();
    crate::ticketbase::row_index(&mut l, 0, 1, block_x).map_err(Error::Base)?;
    let rbytes = rw.wrapping_mul(4);
    l.push((sm70::mov_imm(2, p.w as u32).map_err(e)?, format!("MOV R2, {:#x}", p.w as u32)));
    l.push((fp::imad_imm(2, 0, rbytes, 2).map_err(f)?, format!("IMAD R2, R0, {rbytes}, R2")));
    l.push((sm70::mov_imm(3, hi(p.w)).map_err(e)?, format!("MOV R3, {:#x}", hi(p.w))));
    l.push((sm70::mov_imm(4, table as u32).map_err(e)?, format!("MOV R4, {:#x}", table as u32)));
    l.push((sm70::mov_imm(5, hi(table)).map_err(e)?, format!("MOV R5, {:#x}", hi(table))));
    l.push((sm70::mov_imm(7, hi(table)).map_err(e)?, format!("MOV R7, {:#x}", hi(table))));
    for a in 0..accumulators {
        l.push((sm70::mov_imm(13 + a, 0).map_err(e)?, format!("MOV R{}, 0", 13 + a)));
    }
    let start = l.len();
    l.push((bits::load_global(8, 2, 0, 4).map_err(b)?, "LDG.E.128 R8, [R2.64]".into()));
    let mask = (lv - 1) << 2;
    for q in 0..bw {
        let bit = q * tb;
        let (wr, s) = (8 + (bit / 32) as u8, bit % 32);
        if s == 0 {
            l.push((ops::shl_imm(1, wr, 2).map_err(o)?, format!("SHL R1, R{wr}, 2")));
        } else {
            l.push((bits::shr_imm(1, wr, (s - 2) as u8, false).map_err(b)?, format!("SHR.U32 R1, R{wr}, {}", s - 2)));
        }
        l.push((bits::lop_imm(1, 1, mask, bits::Logic::And).map_err(b)?, format!("LOP3.AND R1, R1, {mask:#x}")));
        l.push((ops::iadd3(6, 4, 1).map_err(o)?, "IADD3 R6, R4, R1, RZ".into()));
        let off = 4 * lv * q;
        l.push((ops::load_global_32(12, 6, off as i32).map_err(o)?, format!("LDG.E.32 R12, [R6.64+{off:#x}]")));
        let acc = 13 + (q % accumulators as u32) as u8;
        l.push((fp::fadd(acc, acc, 12).map_err(f)?, format!("FADD R{acc}, R{acc}, R12")));
    }
    let step = 4 * lv * bw;
    // Never 0: the table check above keeps (table & 0xFFFF_FFFF) + tbytes below 2^32.
    let end = (table as u32).wrapping_add(tbytes as u32);
    l.push((ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    l.push((ops::iadd3_imm(4, 4, step).map_err(o)?, format!("IADD3 R4, R4, {step}, RZ")));
    l.push((ops::isetp_imm(0, ops::Cmp::Lt, false, 4, end).map_err(o)?, format!("ISETP.LT.U32 P0, R4, {end:#x}")));
    let back = -(((l.len() + 1 - start) * 16) as i32);
    l.push((ops::bra(back, Some((0, false))).map_err(o)?, format!("@P0 BRA {:#06x}", start * 16)));
    if accumulators >= 2 {
        l.push((fp::fadd(13, 13, 14).map_err(f)?, "FADD R13, R13, R14".into()));
    }
    if accumulators == 4 {
        l.push((fp::fadd(15, 15, 16).map_err(f)?, "FADD R15, R15, R16".into()));
        l.push((fp::fadd(13, 13, 15).map_err(f)?, "FADD R13, R13, R15".into()));
    }
    l.push((sm70::mov_imm(2, p.y as u32).map_err(e)?, format!("MOV R2, {:#x}", p.y as u32)));
    l.push((fp::imad_imm(2, 0, 4, 2).map_err(f)?, "IMAD R2, R0, 4, R2".into()));
    l.push((sm70::mov_imm(3, hi(p.y)).map_err(e)?, format!("MOV R3, {:#x}", hi(p.y))));
    l.push((sm70::nop(), "NOP".into()));
    l.push((sm70::store_global_32(2, 13, 0).map_err(e)?, "STG.E.32 [R2.64], R13".into()));
    l.push((sm70::exit(), "EXIT".into()));
    crate::ticketbase::finish(l, 12 + accumulators as u32, 0).map_err(Error::Base)
}
