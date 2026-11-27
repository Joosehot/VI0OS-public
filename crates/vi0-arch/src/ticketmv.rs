//! Matrix times vector, y = W * x, with W as bags of tickets (`crate::bags`). Each ticket is
//! swapped for its value in registers and multiplied at once: way 4a (Booth, the codebook in the
//! block's shared memory) and way 4b (Pocket, 2-bit tickets, the four values in registers, picked
//! by selects). Fact (a): the sm70bits encoders (shifts, LOP3, SEL, wide and shared loads and
//! stores) have NOT been run on the card yet. Fact (b): a NOP stands right before every store.
//! Fact (c): registers = highest GPR + 1 + RESERVED_GPRS. Fact (d): serial schedule, delay 15.
//! Fact (e): every thread stores y[row] only; the host checks a row with `crate::bags::row_sum`.
//! Fully qualified paths only, so no `use` line can clash with section 2.

/// How a ticket is swapped for its codebook value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// 4a: the codebook in the block's shared memory; a lookup is one shared load.
    Booth,
    /// 4b: 2-bit tickets only; the four values in registers, chosen by three selects.
    Pocket,
}

/// What made a ticket product impossible to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Bags(crate::bags::Error),
    PocketNeeds2Bit { ticket_bits: u8 },
    Codebook { needed: u32, given: usize },
    NotMultiple { n: u32, bag_weights: u32 },
    Empty,
    Accumulators { accumulators: u8 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    Base(crate::ticketbase::Error),
    Encode(crate::sm70::Error),
    Ops(crate::sm70ops::Error),
    Fp(crate::sm70fp::Error),
    Bits(crate::sm70bits::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Bags(e) => write!(f, "bag layout: {e}"),
            Error::PocketNeeds2Bit { ticket_bits } => write!(f, "the pocket way needs 2-bit tickets, got {ticket_bits}-bit tickets"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but the layout needs exactly {needed}"),
            Error::NotMultiple { n, bag_weights } => write!(f, "n = {n} is not a positive multiple of {bag_weights}, the tickets in one bag"),
            Error::Empty => write!(f, "the matrix has no rows: m must be at least 1"),
            Error::Accumulators { accumulators } => write!(f, "{accumulators} accumulators: must be 1, 2 or 4"),
            Error::Unaligned { name, address, align } => write!(f, "array {name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::Base(e) => write!(f, "{e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
            Error::Ops(e) => write!(f, "instruction encoding: {e}"),
            Error::Fp(e) => write!(f, "instruction encoding: {e}"),
            Error::Bits(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// Instructions of the loop body for one bag: 1 LDG.128 of the bag, bag_weights / 4 LDG.128 of x,
/// the per-ticket code (Booth 4: shift, AND, LDS, FFMA; Pocket 8: 2 AND, 2 ISETP, 3 SEL, FFMA),
/// and 5 to end the round (two address steps, counter, compare, branch).
/// 4-bit Booth 142, 2-bit Booth 278, 2-bit Pocket 534; 0 for a layout or way that cannot be built.
pub fn bag_instructions(layout: &crate::bags::Layout, way: Way) -> u32 {
    let bw = match crate::bags::bag_weights(layout) { Ok(b) => b, Err(_) => return 0 };
    let per = match way {
        Way::Booth => 4,
        Way::Pocket if layout.ticket_bits == 2 => 8,
        Way::Pocket => return 0,
    };
    1 + bw / 4 + per * bw + 5
}

/// y = W * x with W as bags, one thread a row (ways 4a Booth and 4b Pocket).
/// Registers: R0 row, R1 counter (scratch in row_index), R2:R3 the bag address of the row,
/// R4:R5 the address of x for the bag, R6:R7 the y address at the end, R8..R11 the bag,
/// R12..R15 accumulators, R16..R18 ticket scratch and value, R20..R23 Pocket's codebook,
/// R24.. the bag's elements of x (32 or 64 registers).
/// Loop body for one bag (see `bag_instructions`): 1 LDG.128 of the bag, bag_weights / 4
/// LDG.128 of x, the per-ticket code, then 5 (two address steps, counter, ISETP.LT, @P0 BRA).
/// Booth: one ticket is 4 instructions (SHR by shift - 2, or SHL by 2 for ticket 0 of a word;
/// AND with 4 * (levels - 1); LDS; FFMA): 142 a 4-bit bag, 278 a 2-bit bag.
/// Pocket: one ticket is 8 (two ANDs with a one-bit mask, two ISETP.NE with 0, three SEL,
/// FFMA): 534 a bag. Fact (a): LOP3, SHR, SEL, LDG.128, LDS and STS have NOT run on the card.
/// Fact (b): a NOP before every store (shared and global). Fact (c): registers from the highest
/// GPR via `ticketbase::finish`, which also schedules by fact (d). Fact (e): every thread stores
/// at y[row] only; the host checks a row with `crate::bags::row_sum` (same order, same bits).
pub fn build(layout: &crate::bags::Layout, way: Way, p: &crate::ticketbase::Product, codebook: &[f32], block_x: u32, accumulators: u8) -> Result<crate::ticketbase::Built, Error> {
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp as fp;
    use crate::sm70ops::{self as ops, Cmp};
    use crate::sm70::{mov_imm, nop, store_global_32, exit};
    let bw = crate::bags::bag_weights(layout).map_err(Error::Bags)?;
    let lv = crate::bags::levels(layout).map_err(Error::Bags)?;
    if way == Way::Pocket && layout.ticket_bits != 2 {
        return Err(Error::PocketNeeds2Bit { ticket_bits: layout.ticket_bits });
    }
    if codebook.len() != lv as usize {
        return Err(Error::Codebook { needed: lv, given: codebook.len() });
    }
    if !matches!(accumulators, 1 | 2 | 4) {
        return Err(Error::Accumulators { accumulators });
    }
    let n = p.n;
    if n == 0 { return Err(Error::Empty); }
    if n % bw != 0 { return Err(Error::NotMultiple { n, bag_weights: bw }); }
    let rw = crate::bags::row_words(layout, n).map_err(Error::Bags)?;
    let row_bytes = 4 * u64::from(rw);
    for (name, address, align, bytes) in [
        ("w", p.w, 16u64, u64::from(p.m) * row_bytes),
        ("x", p.x, 16, 4 * u64::from(n)),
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
    let bits_t = layout.ticket_bits as u32;
    match way {
        Way::Booth => {
            for (v, c) in codebook.iter().enumerate() {
                let cb = c.to_bits();
                l.push((mov_imm(16, cb).map_err(e)?, alloc::format!("MOV R16, {cb:#x}")));
                l.push((nop(), "NOP".into()));
                l.push((bits::store_shared_32(None, 16, 4 * v as i32).map_err(b)?, alloc::format!("STS.32 [RZ+{:#x}], R16", 4 * v)));
            }
        }
        Way::Pocket => {
            for (v, c) in codebook.iter().enumerate() {
                let (r, cb) = (20 + v as u8, c.to_bits());
                l.push((mov_imm(r, cb).map_err(e)?, alloc::format!("MOV R{r}, {cb:#x}")));
            }
        }
    }
    let rb = row_bytes as u32;
    l.push((mov_imm(2, lo(p.w)).map_err(e)?, alloc::format!("MOV R2, {:#x}", lo(p.w))));
    l.push((fp::imad_imm(2, 0, rb, 2).map_err(f)?, alloc::format!("IMAD R2, R0, {rb}, R2")));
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
    let mask = 4 * (lv - 1);
    for j in 0..bw {
        let (wd, s) = (8 + (j * bits_t / 32) as u8, j * bits_t % 32);
        let acc = 12 + (j % accumulators as u32) as u8;
        let xr = 24 + j as u8;
        match way {
            Way::Booth => {
                if s == 0 {
                    l.push((ops::shl_imm(16, wd, 2).map_err(o)?, alloc::format!("SHL R16, R{wd}, 2")));
                } else {
                    l.push((bits::shr_imm(16, wd, (s - 2) as u8, false).map_err(b)?, alloc::format!("SHR.U32 R16, R{wd}, {}", s - 2)));
                }
                l.push((bits::lop_imm(16, 16, mask, Logic::And).map_err(b)?, alloc::format!("LOP3.AND R16, R16, {mask:#x}")));
                l.push((bits::load_shared_32(17, Some(16), 0).map_err(b)?, "LDS.32 R17, [R16]".into()));
            }
            Way::Pocket => {
                l.push((bits::lop_imm(16, wd, 1 << s, Logic::And).map_err(b)?, alloc::format!("LOP3.AND R16, R{wd}, {:#x}", 1u32 << s)));
                l.push((bits::lop_imm(18, wd, 2 << s, Logic::And).map_err(b)?, alloc::format!("LOP3.AND R18, R{wd}, {:#x}", 2u32 << s)));
                l.push((ops::isetp_imm(0, Cmp::Ne, false, 16, 0).map_err(o)?, "ISETP.NE.U32 P0, R16, 0".into()));
                l.push((ops::isetp_imm(1, Cmp::Ne, false, 18, 0).map_err(o)?, "ISETP.NE.U32 P1, R18, 0".into()));
                l.push((bits::sel(17, 0, false, 21, 20).map_err(b)?, "SEL R17, R21, R20, P0".into()));
                l.push((bits::sel(16, 0, false, 23, 22).map_err(b)?, "SEL R16, R23, R22, P0".into()));
                l.push((bits::sel(17, 1, false, 16, 17).map_err(b)?, "SEL R17, R16, R17, P1".into()));
            }
        }
        l.push((fp::ffma(acc, 17, xr, acc).map_err(f)?, alloc::format!("FFMA R{acc}, R17, R{xr}, R{acc}")));
    }
    let bags = n / bw;
    l.push((ops::iadd3_imm(2, 2, 16).map_err(o)?, "IADD3 R2, R2, 16, RZ".into()));
    l.push((ops::iadd3_imm(4, 4, 4 * bw).map_err(o)?, alloc::format!("IADD3 R4, R4, {}, RZ", 4 * bw)));
    l.push((ops::iadd3_imm(1, 1, 1).map_err(o)?, "IADD3 R1, R1, 1, RZ".into()));
    l.push((ops::isetp_imm(0, Cmp::Lt, false, 1, bags).map_err(o)?, alloc::format!("ISETP.LT.U32 P0, R1, {bags}")));
    let back = -(((l.len() + 1 - start) * 16) as i32);
    l.push((ops::bra(back, Some((0, false))).map_err(o)?, alloc::format!("@P0 BRA {:#06x}", start * 16)));
    if accumulators >= 2 {
        l.push((fp::fadd(12, 12, 13).map_err(f)?, "FADD R12, R12, R13".into()));
    }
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
    let highest = 24 + bw - 1;
    let shared = if way == Way::Booth { 4 * lv } else { 0 };
    crate::ticketbase::finish(l, highest, shared).map_err(Error::Base)
}
