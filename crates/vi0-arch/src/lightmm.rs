//! The Lightning matrix product: C = A * B in 32-bit floats. A block keeps tiles of A and B
//! in shared memory with two buffers: fetcher threads bring the next tile in while worker
//! threads compute the current one from shared memory, each worker a register tile of C as
//! `crate::tilemm`. With a work queue the kernel is persistent: a block takes the next block
//! of C from a global counter by an atomic add until none is left.
//! Facts: (a) the barrier and the atomic add (`crate::sm70sync`) and predicated instructions
//! other than BRA have never run on the card; (b) a NOP right before every store; (c) registers
//! = highest + 1 + RESERVED_GPRS; (d) `sm70timed::apply` then `sm70sync::finish`; (e) a wrong
//! kernel raises nothing: check C with `crate::fpmatmul::element(.., 1, ..)`.
//! Fully qualified paths only, so no `use` line can clash with section 2.

/// A block's crew and tiles (see the module comment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub tile: crate::tilemm::Tile,
    pub workers: [u32; 2],
    pub fetchers: u32,
    pub depth: u32,
    pub queue: Option<u64>,
    /// WIDE: the A part of a shared buffer is stored TRANSPOSED (element (row, j) at 4 * (j * BR + row)),
    /// so the a values a worker needs for one step lie side by side, and a worker loads its a and b
    /// values with 128-bit shared loads (4 values an instruction): tile.rows / 4 + tile.cols / 4 loads a
    /// step instead of tile.rows + tile.cols. Needs tile.rows of 4 or 8. The 128-bit shared load has
    /// not run on the card.
    pub wide: bool,
}

/// The kernel, its descriptor register count, the shared memory of a block, the barriers it
/// uses (always 1) and a listing.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub words: alloc::vec::Vec<u32>,
    pub registers: u32,
    pub shared_bytes: u32,
    pub barriers: u8,
    pub listing: alloc::vec::Vec<alloc::string::String>,
}

/// What made the kernel or its launch impossible.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Tile { rows: u8, cols: u8 },
    Workers { workers: [u32; 2] },
    Fetchers { fetchers: u32 },
    Depth { depth: u32 },
    BlockTooLarge { threads: u64 },
    NotMultiple { name: &'static str, size: u32, multiple: u64 },
    NotPowerOfTwo { name: &'static str, value: u32 },
    FetchSplit { part: &'static str, chunks: u32, fetchers: u32 },
    Unaligned { name: &'static str, address: u64, align: u64 },
    Crosses4GiB { name: &'static str, address: u64, bytes: u64 },
    OffsetTooLarge { field: &'static str, offset: u64 },
    Registers { highest: u32 },
    PersistentBlocks,
    Shape(crate::fpkernels::Error),
    Encode(alloc::string::String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Tile { rows, cols } => write!(f, "tile {rows}x{cols}: rows must be 1, 2, 4 or 8 and cols 4 or 8"),
            Error::Workers { workers } => write!(f, "workers {}x{}: each side must be a power of two, at least 1", workers[0], workers[1]),
            Error::Fetchers { fetchers } => write!(f, "{fetchers} fetchers: must be a power of two, at least 1"),
            Error::Depth { depth } => write!(f, "depth {depth}: a tile must be 4, 8, 16 or 32 steps"),
            Error::BlockTooLarge { threads } => write!(f, "a block of {threads} threads: at most 1024"),
            Error::NotMultiple { name, size, multiple } => write!(f, "{name} = {size} is not a multiple of {multiple}"),
            Error::NotPowerOfTwo { name, value } => write!(f, "{name} = {value} is not a power of two"),
            Error::FetchSplit { part, chunks, fetchers } => write!(f, "the {part} part of a tile has {chunks} chunks of 16 bytes, which {fetchers} fetchers cannot share evenly in the fetch's pattern"),
            Error::Unaligned { name, address, align } => write!(f, "{name} at {address:#x} is not a multiple of {align} bytes"),
            Error::Crosses4GiB { name, address, bytes } => write!(f, "array {name} at {address:#x} with {bytes} bytes passes a 4 GiB boundary"),
            Error::OffsetTooLarge { field, offset } => write!(f, "{field} offset {offset} bytes does not fit the signed 24-bit field (at most 8388607)"),
            Error::Registers { highest } => write!(f, "the kernel needs register R{highest}, above R250"),
            Error::PersistentBlocks => write!(f, "a persistent launch needs at least 1 block"),
            Error::Shape(e) => write!(f, "matrices: {e}"),
            Error::Encode(e) => write!(f, "instruction encoding: {e}"),
        }
    }
}

/// workers[0] * workers[1] + fetchers: the launch's block is [block_threads, 1, 1].
pub fn block_threads(cfg: &Config) -> u32 {
    cfg.workers[0].wrapping_mul(cfg.workers[1]).wrapping_add(cfg.fetchers)
}

/// Checks the tile, crew and depth (the order of the conventions).
fn check_cfg(cfg: &Config) -> Result<(), Error> {
    let t = cfg.tile;
    if !matches!(t.rows, 1 | 2 | 4 | 8) || !matches!(t.cols, 4 | 8) { return Err(Error::Tile { rows: t.rows, cols: t.cols }); }
    if !cfg.workers[0].is_power_of_two() || !cfg.workers[1].is_power_of_two() { return Err(Error::Workers { workers: cfg.workers }); }
    if !cfg.fetchers.is_power_of_two() { return Err(Error::Fetchers { fetchers: cfg.fetchers }); }
    if !matches!(cfg.depth, 4 | 8 | 16 | 32) { return Err(Error::Depth { depth: cfg.depth }); }
    let threads = cfg.workers[0] as u64 * cfg.workers[1] as u64 + cfg.fetchers as u64;
    if threads > 1024 { return Err(Error::BlockTooLarge { threads }); }
    Ok(())
}

/// (m / block_rows) * (n / block_cols): the blocks of C.
pub fn items(mx: &crate::fpkernels::Matrices, cfg: &Config) -> Result<u32, Error> {
    use crate::fpkernels::Error as K;
    check_cfg(cfg)?;
    if mx.m == 0 || mx.n == 0 { return Err(Error::Shape(K::ZeroDimension { m: mx.m, n: mx.n })); }
    if mx.k == 0 { return Err(Error::Shape(K::ZeroK)); }
    let br = cfg.workers[1] as u64 * cfg.tile.rows as u64;
    let bc = cfg.workers[0] as u64 * cfg.tile.cols as u64;
    if mx.m as u64 % br != 0 { return Err(Error::NotMultiple { name: "m", size: mx.m, multiple: br }); }
    if mx.n as u64 % bc != 0 { return Err(Error::NotMultiple { name: "n", size: mx.n, multiple: bc }); }
    if mx.k % cfg.depth != 0 { return Err(Error::NotMultiple { name: "k", size: mx.k, multiple: cfg.depth as u64 }); }
    let cols = (mx.n as u64 / bc) as u32;
    if !cols.is_power_of_two() { return Err(Error::NotPowerOfTwo { name: "n / block_cols", value: cols }); }
    Ok(((mx.m as u64 / br) * cols as u64) as u32)
}

/// With a queue [persistent_blocks, 1, 1] blocks (at least 1), else [items, 1, 1];
/// the block [block_threads, 1, 1].
pub fn grid(mx: &crate::fpkernels::Matrices, cfg: &Config, persistent_blocks: u32) -> Result<([u32; 3], [u32; 3]), Error> {
    let it = items(mx, cfg)?;
    let blocks = match cfg.queue {
        Some(_) if persistent_blocks == 0 => return Err(Error::PersistentBlocks),
        Some(_) => persistent_blocks,
        None => it,
    };
    Ok(([blocks, 1, 1], [block_threads(cfg), 1, 1]))
}

/// 2 * m * k * n.
pub fn operations(mx: &crate::fpkernels::Matrices) -> u64 {
    2 * mx.m as u64 * mx.k as u64 * mx.n as u64
}

/// 16 (the item's word and padding) + 2 buffers of 4 * (BR * D + D * BC) bytes.
pub fn shared_bytes(cfg: &Config) -> u32 {
    let br = cfg.workers[1].wrapping_mul(cfg.tile.rows as u32);
    let bc = cfg.workers[0].wrapping_mul(cfg.tile.cols as u32);
    16 + 2 * 4 * (br * cfg.depth + cfg.depth * bc)
}

/// One step j of a worker: rows + cols shared loads, rows * cols FFMA, 2 pointer steps,
/// counter, ISETP, BRA.
pub fn worker_step_instructions(cfg: &Config) -> u32 {
    let (r, c) = (cfg.tile.rows as u32, cfg.tile.cols as u32);
    if cfg.wide { r / 4 + c / 4 + r * c + 5 } else { r + c + r * c + 5 }
}

/// One tile's fetch by one fetcher: CA + CB 128-bit loads, then a NOP and a shared store for
/// each of their 4 * (CA + CB) words: 9 * (CA + CB). Pointer setup is not counted.
pub fn fetch_instructions(cfg: &Config) -> u32 {
    let f = cfg.fetchers.max(1);
    let br = cfg.workers[1] * cfg.tile.rows as u32;
    let bc = cfg.workers[0] * cfg.tile.cols as u32;
    let ca = br * cfg.depth / 4 / f;
    let cb = cfg.depth * bc / 4 / f;
    9 * (ca + cb)
}

// Section 2: build. Fully qualified paths only, so no `use` line can clash with section 1.

fn s2_enc<E: core::fmt::Display>(e: E) -> Error {
    Error::Encode(alloc::format!("{e}"))
}

/// The Lightning kernel. One element's order is the plain sum over j from +0.0 with one
/// accumulator: exactly `crate::fpmatmul::element(.., 1, ..)`.
/// - Registers: R0 t; R1 kt (tile counter); R2:R3 the queue's address; R4:R5 a fetcher's A
///   pointer; R6:R7 its B pointer; R8:R9 a worker's C address; R10 the item; R11 r0; R12 c0;
///   R13 j (worker) or f (fetcher setup); R14 pa (worker) or the buffer address (fetcher);
///   R15 pb (worker) or 16 + 16f (fetcher); R16 the constant 1; R17, R18 a worker's buffer-0
///   bases of a and b (R17 a fetcher's scratch); R19 scratch; a_i R(20+i), b_c R(28+c),
///   acc[i][c] R(36 + i*cols + c); a fetcher's loaded chunks R20.. (4 a chunk).
/// - Predicates: P0 loop compares and item >= items; P1 t >= W (a fetcher); P2 kt + 1 < T;
///   P3 t == 0 (the queue taker).
/// - Shared memory: word 0 the item, then buffers u at 16 + u * BUF, A part row-major
///   (row, j) at 4 * (row * D + j), B part at AOFF = 4 * BR * D, (j, col) at AOFF + 4 * (j * BC + col).
/// - A worker's step: rows + cols LDS, rows * cols FFMA, 5 more (`worker_step_instructions`).
///   A fetcher's tile: CA + CB LDG.128, then a NOP and an STS for each word (`fetch_instructions`).
/// - Fact (a): BAR, ATOM and predicated instructions other than BRA never ran on the card.
///   Fact (b): a NOP before every store. Fact (c): registers = highest + 1 + RESERVED_GPRS.
///   Fact (d): `sm70timed::apply`, then `sm70sync::finish`. Fact (e): the host checks C.
pub fn build(mx: &crate::fpkernels::Matrices, cfg: &Config) -> Result<Built, Error> {
    use crate::sm70::{exit, mov_imm, nop, store_global_32, Inst};
    use crate::sm70bits::{self as bits, Logic};
    use crate::sm70fp::imad_imm;
    use crate::sm70ops::{self as ops, iadd3_imm, isetp_imm, shl_imm, Cmp};
    use crate::sm70sync as sync;
    let e = s2_enc::<crate::sm70::Error>;
    let o = s2_enc::<crate::sm70ops::Error>;
    let f = s2_enc::<crate::sm70fp::Error>;
    let bt = s2_enc::<crate::sm70bits::Error>;
    let sy = s2_enc::<crate::sm70sync::Error>;
    let tile = cfg.tile;
    if !matches!(tile.rows, 1 | 2 | 4 | 8) || !matches!(tile.cols, 4 | 8) {
        return Err(Error::Tile { rows: tile.rows, cols: tile.cols });
    }
    let [w0, w1] = cfg.workers;
    if !w0.is_power_of_two() || !w1.is_power_of_two() { return Err(Error::Workers { workers: cfg.workers }); }
    let fe = cfg.fetchers;
    if !fe.is_power_of_two() { return Err(Error::Fetchers { fetchers: fe }); }
    let d = cfg.depth;
    if !matches!(d, 4 | 8 | 16 | 32) { return Err(Error::Depth { depth: d }); }
    let threads = w0 as u64 * w1 as u64 + fe as u64;
    if threads > 1024 { return Err(Error::BlockTooLarge { threads }); }
    let crate::fpkernels::Matrices { a, b, c, m, k, n } = *mx;
    if m == 0 || n == 0 { return Err(Error::Shape(crate::fpkernels::Error::ZeroDimension { m, n })); }
    if k == 0 { return Err(Error::Shape(crate::fpkernels::Error::ZeroK)); }
    let it = items(mx, cfg)?;
    let (rows, cols) = (tile.rows as u32, tile.cols as u32);
    let ww = w0 * w1;
    let (br, bc) = (w1 * rows, w0 * cols);
    let (tt, nb, d4, c4) = (k / d, n / bc, d / 4, bc / 4);
    if k % 4 != 0 { return Err(Error::NotMultiple { name: "k", size: k, multiple: 4 }); }
    if n % 4 != 0 { return Err(Error::NotMultiple { name: "n", size: n, multiple: 4 }); }
    for (part, chunks, mult) in [("A", br * d / 4, d4), ("B", d * bc / 4, c4)] {
        if fe % mult != 0 || chunks % fe != 0 { return Err(Error::FetchSplit { part, chunks, fetchers: fe }); }
    }
    if cfg.wide && !matches!(tile.rows, 4 | 8) {
        return Err(Error::Tile { rows: tile.rows, cols: tile.cols });
    }
    let (ca, cb) = (br * d / 4 / fe, d * bc / 4 / fe);
    let (sa, sb) = (fe / d4, fe / c4);
    let (m6, k6, n6) = (m as u64, k as u64, n as u64);
    let mut arrays = alloc::vec![("a", a, 16u64, 4 * m6 * k6), ("b", b, 16, 4 * k6 * n6), ("c", c, 4, 4 * m6 * n6)];
    if let Some(q) = cfg.queue { arrays.push(("queue", q, 4, 4)); }
    for (name, address, align, bytes) in arrays {
        if address % align != 0 { return Err(Error::Unaligned { name, address, align }); }
        if (address & 0xFFFF_FFFF) + bytes > 1 << 32 { return Err(Error::Crosses4GiB { name, address, bytes }); }
    }
    for (field, offset) in [
        ("a load", 4 * k6 * (ca as u64 - 1) * sa as u64),
        ("b load", 4 * n6 * (cb as u64 - 1) * sb as u64),
        ("c store", 4 * (n6 * (rows as u64 - 1) + cols as u64 - 1)),
    ] {
        if offset > 0x7F_FFFF { return Err(Error::OffsetTooLarge { field, offset }); }
    }
    let highest = (35 + rows * cols).max(19 + 4 * (ca + cb));
    if highest > 250 { return Err(Error::Registers { highest }); }
    let aoff = 4 * br * d;
    let buf = 4 * (br * d + d * bc);
    let lg = |v: u32| v.trailing_zeros() as u8;
    let lo = |v: u64| v as u32;
    let hi = |v: u64| (v >> 32) as u32;
    let mut l: alloc::vec::Vec<Inst> = alloc::vec::Vec::new();
    // Fetch of one tile into the buffer whose address is in R14.
    let fetch = |l: &mut alloc::vec::Vec<Inst>| -> Result<(), Error> {
        for i in 0..ca {
            l.push(bits::load_global(20 + 4 * i as u8, 4, (4 * k * i * sa) as i32, 4).map_err(bt)?);
        }
        for i in 0..cb {
            l.push(bits::load_global(20 + 4 * (ca + i) as u8, 6, (4 * n * i * sb) as i32, 4).map_err(bt)?);
        }
        l.push(iadd3_imm(4, 4, 4 * d).map_err(o)?);
        l.push(iadd3_imm(6, 6, (4 * d).wrapping_mul(n)).map_err(o)?);
        for (first, count, base) in [(0, ca, 0), (ca, cb, aoff)] {
            for i in 0..count {
                for w in 0..4 {
                    l.push(nop());
                    let r = 20 + (4 * (first + i) + w) as u8;
                    if cfg.wide && first == 0 {
                        // Transposed: word w of the chunk is step 4 * j4 + w, row (f / d4) + i * sa: from R19.
                        l.push(bits::store_shared_32(Some(19), r, (4 * br * w + 4 * sa * i) as i32).map_err(bt)?);
                    } else {
                        l.push(bits::store_shared_32(Some(14), r, (base + 16 * fe * i + 4 * w) as i32).map_err(bt)?);
                    }
                }
            }
        }
        Ok(())
    };
    l.push(ops::s2r(0, ops::SV_TID_X).map_err(o)?);
    l.push(isetp_imm(1, Cmp::Ge, false, 0, ww).map_err(o)?);
    if let Some(q) = cfg.queue {
        l.push(mov_imm(2, lo(q)).map_err(e)?);
        l.push(mov_imm(3, hi(q)).map_err(e)?);
        l.push(mov_imm(16, 1).map_err(e)?);
        l.push(isetp_imm(3, Cmp::Lt, false, 0, 1).map_err(o)?);
    }
    let item = l.len();
    if cfg.queue.is_some() {
        l.push(ops::predicated(sync::atom_add_global_32(10, 2, 0, 16).map_err(sy)?, 3, false).map_err(o)?);
        l.push(ops::predicated(nop(), 3, false).map_err(o)?);
        l.push(ops::predicated(bits::store_shared_32(None, 10, 0).map_err(bt)?, 3, false).map_err(o)?);
        l.push(sync::bar());
        l.push(bits::load_shared_32(10, None, 0).map_err(bt)?);
        l.push(isetp_imm(0, Cmp::Ge, false, 10, it).map_err(o)?);
        l.push(ops::predicated(exit(), 0, false).map_err(o)?);
    } else {
        l.push(ops::s2r(10, ops::SV_CTAID_X).map_err(o)?);
    }
    l.push(bits::lop_imm(13, 10, nb - 1, Logic::And).map_err(bt)?);
    l.push(bits::shr_imm(14, 10, lg(nb), false).map_err(bt)?);
    l.push(shl_imm(11, 14, lg(br)).map_err(o)?);
    l.push(shl_imm(12, 13, lg(bc)).map_err(o)?);
    l.push(mov_imm(1, 0).map_err(e)?);
    let to_worker = l.len();
    l.push(nop());
    // Fetchers: pointers, tile 0 into buffer 0, then the tile loop.
    l.push(iadd3_imm(13, 0, ww.wrapping_neg()).map_err(o)?);
    l.push(bits::lop_imm(14, 13, d4 - 1, Logic::And).map_err(bt)?);
    l.push(bits::shr_imm(17, 13, lg(d4), false).map_err(bt)?);
    let k4 = k.wrapping_mul(4);
    l.push(mov_imm(4, lo(a)).map_err(e)?);
    l.push(imad_imm(4, 11, k4, 4).map_err(f)?);
    l.push(imad_imm(4, 17, k4, 4).map_err(f)?);
    l.push(imad_imm(4, 14, 16, 4).map_err(f)?);
    l.push(mov_imm(5, hi(a)).map_err(e)?);
    if cfg.wide {
        // R18: where this fetcher's first A word goes in buffer 0 when A is stored transposed.
        l.push(mov_imm(18, 16).map_err(e)?);
        l.push(imad_imm(18, 14, 16 * br, 18).map_err(f)?);
        l.push(imad_imm(18, 17, 4, 18).map_err(f)?);
    }
    l.push(bits::lop_imm(14, 13, c4 - 1, Logic::And).map_err(bt)?);
    l.push(bits::shr_imm(17, 13, lg(c4), false).map_err(bt)?);
    l.push(mov_imm(6, lo(b)).map_err(e)?);
    l.push(imad_imm(6, 12, 4, 6).map_err(f)?);
    l.push(imad_imm(6, 14, 16, 6).map_err(f)?);
    l.push(imad_imm(6, 17, n.wrapping_mul(4), 6).map_err(f)?);
    l.push(mov_imm(7, hi(b)).map_err(e)?);
    l.push(mov_imm(15, 16).map_err(e)?);
    l.push(imad_imm(15, 13, 16, 15).map_err(f)?);
    l.push(iadd3_imm(14, 15, 0).map_err(o)?);
    if cfg.wide {
        l.push(iadd3_imm(19, 18, 0).map_err(o)?);
    }
    fetch(&mut l)?;
    l.push(sync::bar());
    let floop = l.len();
    l.push(iadd3_imm(13, 1, 1).map_err(o)?);
    l.push(isetp_imm(2, Cmp::Lt, false, 13, tt).map_err(o)?);
    let fskip_at = l.len();
    l.push(nop());
    l.push(bits::lop_imm(17, 13, 1, Logic::And).map_err(bt)?);
    l.push(imad_imm(14, 17, buf, 15).map_err(f)?);
    if cfg.wide {
        l.push(imad_imm(19, 17, buf, 18).map_err(f)?);
    }
    fetch(&mut l)?;
    let fskip = l.len();
    l.push(sync::bar());
    l.push(iadd3_imm(1, 1, 1).map_err(o)?);
    l.push(isetp_imm(0, Cmp::Lt, false, 1, tt).map_err(o)?);
    l.push(ops::bra(16 * (floop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    let to_end = l.len();
    l.push(nop());
    // Workers.
    let worker = l.len();
    let acc = |i: u32, cc: u32| (36 + i * cols + cc) as u8;
    for i in 0..rows { for cc in 0..cols { l.push(mov_imm(acc(i, cc), 0).map_err(e)?); } }
    l.push(bits::lop_imm(13, 0, w0 - 1, Logic::And).map_err(bt)?);
    l.push(bits::shr_imm(14, 0, lg(w0), false).map_err(bt)?);
    l.push(mov_imm(17, 16).map_err(e)?);
    l.push(imad_imm(17, 14, if cfg.wide { 4 * rows } else { 4 * rows * d }, 17).map_err(f)?);
    l.push(mov_imm(18, 16 + aoff).map_err(e)?);
    l.push(imad_imm(18, 13, 4 * cols, 18).map_err(f)?);
    l.push(mov_imm(8, lo(c)).map_err(e)?);
    l.push(imad_imm(8, 11, n.wrapping_mul(4), 8).map_err(f)?);
    l.push(imad_imm(8, 14, (4 * rows).wrapping_mul(n), 8).map_err(f)?);
    l.push(imad_imm(8, 12, 4, 8).map_err(f)?);
    l.push(imad_imm(8, 13, 4 * cols, 8).map_err(f)?);
    l.push(mov_imm(9, hi(c)).map_err(e)?);
    l.push(sync::bar());
    let wloop = l.len();
    l.push(bits::lop_imm(19, 1, 1, Logic::And).map_err(bt)?);
    l.push(imad_imm(14, 19, buf, 17).map_err(f)?);
    l.push(imad_imm(15, 19, buf, 18).map_err(f)?);
    l.push(mov_imm(13, 0).map_err(e)?);
    let wstep = l.len();
    if cfg.wide {
        for q in 0..rows / 4 { l.push(bits::load_shared(20 + 4 * q as u8, Some(14), (16 * q) as i32, 4).map_err(bt)?); }
        for q in 0..cols / 4 { l.push(bits::load_shared(28 + 4 * q as u8, Some(15), (16 * q) as i32, 4).map_err(bt)?); }
    } else {
        for i in 0..rows { l.push(bits::load_shared_32(20 + i as u8, Some(14), (4 * d * i) as i32).map_err(bt)?); }
        for cc in 0..cols { l.push(bits::load_shared_32(28 + cc as u8, Some(15), (4 * cc) as i32).map_err(bt)?); }
    }
    for i in 0..rows { for cc in 0..cols {
        let r = acc(i, cc);
        l.push(crate::sm70fp::ffma(r, 20 + i as u8, 28 + cc as u8, r).map_err(f)?);
    } }
    l.push(iadd3_imm(14, 14, if cfg.wide { 4 * br } else { 4 }).map_err(o)?);
    l.push(iadd3_imm(15, 15, 4 * bc).map_err(o)?);
    l.push(iadd3_imm(13, 13, 1).map_err(o)?);
    l.push(isetp_imm(0, Cmp::Lt, false, 13, d).map_err(o)?);
    l.push(ops::bra(16 * (wstep as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    l.push(sync::bar());
    l.push(iadd3_imm(1, 1, 1).map_err(o)?);
    l.push(isetp_imm(0, Cmp::Lt, false, 1, tt).map_err(o)?);
    l.push(ops::bra(16 * (wloop as i32 - l.len() as i32 - 1), Some((0, false))).map_err(o)?);
    for i in 0..rows { for cc in 0..cols {
        l.push(nop());
        l.push(store_global_32(8, acc(i, cc), (4 * (n * i + cc)) as i32).map_err(e)?);
    } }
    let end = l.len();
    if cfg.queue.is_some() {
        l.push(ops::bra(16 * (item as i32 - l.len() as i32 - 1), None).map_err(o)?);
    }
    l.push(exit());
    for (at, target, pred) in [(to_worker, worker, Some((1u8, true))), (fskip_at, fskip, Some((2, true))), (to_end, end, None)] {
        l[at] = ops::bra(16 * (target as i32 - at as i32 - 1), pred).map_err(o)?;
    }
    crate::sm70timed::apply(&mut l).map_err(s2_enc)?;
    sync::finish(&mut l).map_err(sy)?;
    let listing = l.iter().enumerate().map(|(i, inst)| {
        let text = sync::describe(inst).unwrap_or_else(|| bits::describe(inst));
        alloc::format!("{:04x}: {}", i * 16, text)
    }).collect();
    Ok(Built {
        words: l.concat(),
        registers: highest + 1 + crate::sm70::RESERVED_GPRS,
        shared_bytes: shared_bytes(cfg),
        barriers: 1,
        listing,
    })
}
