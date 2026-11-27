//! Lossless gladiators: BF16 weights stored as a sign-and-mantissa byte plane plus a
//! length-limited canonical Huffman stream of their exponents; decoding is bit-identical.

/// Longest code in bits: one 4096-entry table decodes any code in one lookup.
pub const MAX_LEN: u32 = 12;
/// Words in the decode table: one for every 12-bit number.
pub const TABLE_WORDS: usize = 4096;

/// What was wrong with the counts, the lengths, the weights or the stream.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    NoValues,
    NoWeights,
    LengthTooLong { value: u8, length: u8 },
    Kraft { sum_over_4096: u64 },
    NotMultipleOf16 { n: u32 },
    WeightCount { needed: u64, given: usize },
    Row { row: u32, m: u32 },
    Corrupt { row: u32, weight: u32 },
    Bags(crate::bags::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NoValues => write!(f, "no value occurs in the counts, so there is no code to build"),
            Error::NoWeights => write!(f, "no weights were given: the matrix is empty"),
            Error::LengthTooLong { value, length } => write!(f, "value {value} has a code length of {length} bits, above the limit of {MAX_LEN}"),
            Error::Kraft { sum_over_4096 } => write!(f, "the code lengths' Kraft sum is {sum_over_4096}/4096, above 1"),
            Error::NotMultipleOf16 { n } => write!(f, "a row of {n} weights is not a multiple of 16"),
            Error::WeightCount { needed, given } => write!(f, "{given} weights given, but the matrix needs {needed}"),
            Error::Row { row, m } => write!(f, "row {row} is outside the matrix: it has {m} rows"),
            Error::Corrupt { row, weight } => write!(f, "the stream is corrupt at row {row}, weight {weight}"),
            Error::Bags(e) => write!(f, "{e}"),
        }
    }
}

/// The sign-and-mantissa byte (sign in bit 7) and the 8-bit exponent of a BF16 weight.
pub fn split(weight: u16) -> (u8, u8) {
    ((((weight >> 8) & 0x80) | (weight & 0x7F)) as u8, (weight >> 7) as u8)
}

/// The inverse of `split`.
pub fn join(sign_mantissa: u8, exponent: u8) -> u16 {
    ((sign_mantissa as u16 & 0x80) << 8) | ((exponent as u16) << 7) | (sign_mantissa as u16 & 0x7F)
}

/// The 32-bit float bits of a BF16 weight.
pub fn to_f32_bits(weight: u16) -> u32 {
    (weight as u32) << 16
}

/// Huffman code lengths limited to MAX_LEN bits, by package-merge; one value gets length 1.
pub fn code_lengths(counts: &[u64; 256]) -> Result<[u8; 256], Error> {
    let mut syms: alloc::vec::Vec<usize> = (0..256).filter(|&v| counts[v] > 0).collect();
    let mut lengths = [0u8; 256];
    match syms.len() {
        0 => return Err(Error::NoValues),
        1 => { lengths[syms[0]] = 1; return Ok(lengths); }
        _ => {}
    }
    syms.sort_by_key(|&v| (counts[v], v));
    let leaves: alloc::vec::Vec<(u64, [u8; 256])> = syms.iter().map(|&v| {
        let mut c = [0u8; 256];
        c[v] = 1;
        (counts[v], c)
    }).collect();
    let mut list = leaves.clone();
    for _ in 1..MAX_LEN {
        let mut packages = alloc::vec::Vec::with_capacity(list.len() / 2);
        for pair in list.chunks_exact(2) {
            let mut c = pair[0].1;
            for k in 0..256 { c[k] += pair[1].1[k]; }
            packages.push((pair[0].0 + pair[1].0, c));
        }
        let mut merged = alloc::vec::Vec::with_capacity(leaves.len() + packages.len());
        let (mut i, mut j) = (0, 0);
        while i < leaves.len() || j < packages.len() {
            if j >= packages.len() || (i < leaves.len() && leaves[i].0 <= packages[j].0) {
                merged.push(leaves[i].clone()); i += 1;
            } else {
                merged.push(packages[j].clone()); j += 1;
            }
        }
        list = merged;
    }
    for item in list.iter().take(2 * (syms.len() - 1)) {
        for k in 0..256 { lengths[k] += item.1[k]; }
    }
    Ok(lengths)
}

/// Canonical codes: shorter first, equal lengths by value; bit (length - 1) is the first bit.
pub fn canonical(lengths: &[u8; 256]) -> Result<[u16; 256], Error> {
    let mut sum = 0u64;
    for (v, &l) in lengths.iter().enumerate() {
        if l as u32 > MAX_LEN {
            return Err(Error::LengthTooLong { value: v as u8, length: l });
        }
        if l > 0 { sum += 4096 >> l; }
    }
    if sum > 4096 {
        return Err(Error::Kraft { sum_over_4096: sum });
    }
    let mut codes = [0u16; 256];
    let mut code = 0u32;
    for len in 1..=MAX_LEN as u8 {
        for v in 0..256 {
            if lengths[v] == len { codes[v] = code as u16; code += 1; }
        }
        code <<= 1;
    }
    Ok(codes)
}

/// The decode table: entry i (next 12 bits, first bit lowest) is length << 8 | exponent; 0 if none.
pub fn table(lengths: &[u8; 256]) -> Result<alloc::vec::Vec<u32>, Error> {
    let codes = canonical(lengths)?;
    let mut t = alloc::vec![0u32; TABLE_WORDS];
    for v in 0..256 {
        let len = lengths[v] as u32;
        if len == 0 { continue; }
        let r = (codes[v] as u32).reverse_bits() >> (32 - len);
        for k in 0..(1u32 << (MAX_LEN - len)) {
            t[(r | (k << len)) as usize] = (len << 8) | v as u32;
        }
    }
    Ok(t)
}

/// A matrix in the lossless format: exponent codes in `stream`, sign-and-mantissa bytes in `plane`.
#[derive(Clone, Debug, PartialEq)]
pub struct Packed {
    pub m: u32,
    pub n: u32,
    pub lengths: [u8; 256],
    pub table: alloc::vec::Vec<u32>,
    pub stream: alloc::vec::Vec<u32>,
    pub row_offsets: alloc::vec::Vec<u32>,
    pub plane: alloc::vec::Vec<u32>,
}

/// Encodes m x n BF16 weights given row by row; n must be a multiple of 16.
pub fn encode(weights: &[u16], m: u32, n: u32) -> Result<Packed, Error> {
    if n % 16 != 0 { return Err(Error::NotMultipleOf16 { n }); }
    let total = m as u64 * n as u64;
    if total == 0 { return Err(Error::NoWeights); }
    if weights.len() as u64 != total { return Err(Error::WeightCount { needed: total, given: weights.len() }); }
    let mut counts = [0u64; 256];
    for &w in weights { counts[split(w).1 as usize] += 1; }
    let lengths = code_lengths(&counts)?;
    let codes = canonical(&lengths)?;
    let table = table(&lengths)?;
    let mut rev = [0u32; 256];
    for e in 0..256 {
        let (c, l) = (codes[e] as u32, lengths[e] as u32);
        rev[e] = (0..l).fold(0, |r, b| r | ((c >> (l - 1 - b)) & 1) << b);
    }
    let mut stream = alloc::vec::Vec::new();
    let mut row_offsets = alloc::vec::Vec::with_capacity(m as usize + 1);
    let mut plane = alloc::vec![0u32; (total / 4) as usize];
    for (row, ws) in weights.chunks(n as usize).enumerate() {
        row_offsets.push(stream.len() as u32);
        let (mut acc, mut bits) = (0u64, 0u32);
        for (j, &w) in ws.iter().enumerate() {
            let (sm, e) = split(w);
            let i = row * n as usize + j;
            plane[i / 4] |= (sm as u32) << (8 * (i % 4));
            acc |= (rev[e as usize] as u64) << bits;
            bits += lengths[e as usize] as u32;
            if bits >= 32 { stream.push(acc as u32); acc >>= 32; bits -= 32; }
        }
        if bits > 0 { stream.push(acc as u32); }
    }
    row_offsets.push(stream.len() as u32);
    stream.extend_from_slice(&[0, 0]);
    Ok(Packed { m, n, lengths, table, stream, row_offsets, plane })
}

/// The reference decoder of one row, step for step as the GPU kernel does it.
pub fn decode_row(packed: &Packed, row: u32) -> Result<alloc::vec::Vec<u16>, Error> {
    if row >= packed.m { return Err(Error::Row { row, m: packed.m }); }
    let n = packed.n;
    let corrupt = |weight: u32| Error::Corrupt { row, weight };
    let offset = *packed.row_offsets.get(row as usize).ok_or(corrupt(0))? as usize;
    let mut out = alloc::vec::Vec::with_capacity(n as usize);
    let mut pos: u64 = 0;
    for j in 0..n {
        let (w, s) = ((pos >> 5) as usize, (pos & 31) as u32);
        let lo = *packed.stream.get(offset + w).ok_or(corrupt(j))?;
        let hi = *packed.stream.get(offset + w + 1).ok_or(corrupt(j))?;
        let peek = ((lo >> s) | (if s == 0 { 0 } else { hi << (32 - s) })) & 0xFFF;
        let entry = *packed.table.get(peek as usize).ok_or(corrupt(j))?;
        if entry == 0 { return Err(corrupt(j)); }
        let exponent = (entry & 0xFF) as u8;
        pos += (entry >> 8) as u64;
        let i = row as usize * n as usize + j as usize;
        let word = *packed.plane.get(i / 4).ok_or(corrupt(j))?;
        out.push(join((word >> (8 * (i % 4))) as u8, exponent));
    }
    Ok(out)
}

/// Every row, in order.
pub fn decode(packed: &Packed) -> Result<alloc::vec::Vec<u16>, Error> {
    let mut out = alloc::vec::Vec::with_capacity(packed.m as usize * packed.n as usize);
    for row in 0..packed.m { out.extend(decode_row(packed, row)?); }
    Ok(out)
}

/// Bits really stored per weight: stream (without its 2 padding words) plus the plane.
pub fn bits_per_weight(packed: &Packed) -> f64 {
    let mn = packed.m as f64 * packed.n as f64;
    if mn == 0.0 { return 0.0; }
    (32.0 * packed.stream.len().saturating_sub(2) as f64 + 8.0 * mn) / mn
}

/// Bytes of the table and the row offsets.
pub fn overhead_bytes(packed: &Packed) -> u64 {
    4 * TABLE_WORDS as u64 + 4 * (packed.m as u64 + 1)
}

/// Bytes of the stream, padding included.
pub fn stream_bytes(packed: &Packed) -> u64 {
    4 * packed.stream.len() as u64
}

/// One row's dot product with `x`, decoded by `decode_row`, in the order of `bags::row_sum_plain`.
pub fn row_sum(packed: &Packed, row: u32, x: &[f32], accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> Result<f32, Error> {
    row_sum_uncompressed(&decode_row(packed, row)?, x, accumulators, fma)
}

/// The same sum over uncompressed BF16 weights.
pub fn row_sum_uncompressed(weights: &[u16], x: &[f32], accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> Result<f32, Error> {
    let w: alloc::vec::Vec<f32> = weights.iter().map(|&v| f32::from_bits(to_f32_bits(v))).collect();
    crate::bags::row_sum_plain(&w, x, accumulators, fma).map_err(Error::Bags)
}
