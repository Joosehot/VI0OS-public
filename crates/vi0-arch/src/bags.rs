//! Disguised Bits: weights travel as 2- or 4-bit tickets (indices into a codebook of real
//! float values) packed in 128-bit bags, the four 32-bit words one 128-bit load brings.
//! A weight's place in its bag is its identity. Pure host-side logic, no instructions.

use alloc::{vec, vec::Vec};
use core::fmt;

/// What was wrong with a layout, a ticket or the words given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TicketBits { bits: u8 },
    Ticket { index: usize, ticket: u8, levels: u32 },
    TooFewWords { needed: usize, given: usize },
    Position { position: u32, bag_weights: u32 },
    TooFewValues { needed: usize, given: usize },
    Codebook { needed: usize, given: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::TicketBits { bits } => write!(f, "a ticket of {bits} bits is not a layout: tickets are 2 or 4 bits"),
            Error::Ticket { index, ticket, levels } => write!(f, "ticket {ticket} at index {index} is above the codebook: tickets are 0 to {}", levels - 1),
            Error::TooFewWords { needed, given } => write!(f, "{given} words given, but {needed} are needed for the tickets asked"),
            Error::Position { position, bag_weights } => write!(f, "position {position} is outside the bag: a bag holds {bag_weights} tickets"),
            Error::TooFewValues { needed, given } => write!(f, "{given} input values given, but {needed} are needed for the row"),
            Error::Codebook { needed, given } => write!(f, "a codebook of {given} values given, but the layout needs {needed}"),
        }
    }
}

/// How wide one ticket is: 2 or 4 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub ticket_bits: u8,
}

/// A bag is four 32-bit words: what one 128-bit load brings.
pub const BAG_BITS: u32 = 128;

fn check(layout: &Layout) -> Result<(), Error> {
    match layout.ticket_bits {
        2 | 4 => Ok(()),
        bits => Err(Error::TicketBits { bits }),
    }
}

// Unchecked helpers: only called after `check(layout)?`.

fn bag_weights_of(layout: &Layout) -> u32 {
    BAG_BITS / layout.ticket_bits as u32
}

fn levels_of(layout: &Layout) -> u32 {
    1 << layout.ticket_bits
}

fn place_of(layout: &Layout, position: u32) -> (u32, u32) {
    let bit = position as u64 * layout.ticket_bits as u64;
    ((bit / 32) as u32, (bit % 32) as u32)
}

/// `position` must be below `bag_weights_of(layout)`.
fn ticket_of(layout: &Layout, bag: &[u32; 4], position: u32) -> u8 {
    let (w, s) = place_of(layout, position);
    ((bag[w as usize] >> s) & (levels_of(layout) - 1)) as u8
}

fn row_words_of(layout: &Layout, n: u32) -> u32 {
    n.div_ceil(bag_weights_of(layout)) * 4
}

/// Tickets in one bag: 64 (2-bit) or 32 (4-bit).
pub fn bag_weights(layout: &Layout) -> Result<u32, Error> {
    check(layout)?;
    Ok(bag_weights_of(layout))
}

/// The codebook's size: 4 (2-bit) or 16 (4-bit).
pub fn levels(layout: &Layout) -> Result<u32, Error> {
    check(layout)?;
    Ok(levels_of(layout))
}

/// Ticket p occupies bits p * ticket_bits .. of the bag, counted from the lowest bit of
/// word 0: returns (word 0..4, shift within it).
pub fn place(layout: &Layout, position: u32) -> Result<(u32, u32), Error> {
    check(layout)?;
    Ok(place_of(layout, position))
}

/// The ticket at `position` in one bag; `position` must be below `bag_weights`.
pub fn ticket(layout: &Layout, bag: &[u32; 4], position: u32) -> Result<u8, Error> {
    check(layout)?;
    let bw = bag_weights_of(layout);
    if position >= bw {
        return Err(Error::Position { position, bag_weights: bw });
    }
    Ok(ticket_of(layout, bag, position))
}

/// Bags in order; the last bag is padded with ticket 0.
pub fn pack(layout: &Layout, tickets: &[u8]) -> Result<Vec<u32>, Error> {
    check(layout)?;
    let bw = bag_weights_of(layout) as usize;
    let lv = levels_of(layout);
    let mut words = vec![0u32; tickets.len().div_ceil(bw) * 4];
    for (i, &t) in tickets.iter().enumerate() {
        if t as u32 >= lv {
            return Err(Error::Ticket { index: i, ticket: t, levels: lv });
        }
        let (w, s) = place_of(layout, (i % bw) as u32);
        words[i / bw * 4 + w as usize] |= (t as u32) << s;
    }
    Ok(words)
}

/// The first `count` tickets of the bags in `words`.
pub fn unpack(layout: &Layout, words: &[u32], count: usize) -> Result<Vec<u8>, Error> {
    check(layout)?;
    let bw = bag_weights_of(layout) as usize;
    let needed = count.div_ceil(bw) * 4;
    if words.len() < needed {
        return Err(Error::TooFewWords { needed, given: words.len() });
    }
    Ok((0..count).map(|i| {
        let b = i / bw * 4;
        let bag = [words[b], words[b + 1], words[b + 2], words[b + 3]];
        ticket_of(layout, &bag, (i % bw) as u32)
    }).collect())
}

/// Words one row of n weights takes. Each row starts on a bag of its own and is padded to
/// whole bags (the one rule): ceil(n / bag_weights) * 4.
pub fn row_words(layout: &Layout, n: u32) -> Result<u32, Error> {
    check(layout)?;
    Ok(row_words_of(layout, n))
}

/// Bytes of weights an m x n matrix takes in bags.
pub fn bytes_moved(layout: &Layout, m: u32, n: u32) -> Result<u64, Error> {
    check(layout)?;
    Ok(m as u64 * row_words_of(layout, n) as u64 * 4)
}

/// Bytes of the same matrix as plain floats of `float_bits` (16 or 32) bits.
pub fn bytes_plain(m: u32, n: u32, float_bits: u32) -> u64 {
    m as u64 * n as u64 * float_bits as u64 / 8
}

// Section 2: codebooks, row sums and loss. Fully qualified alloc paths only, so no `use` line
// can clash with section 1.

/// Largest codebook a u8 ticket can index.
const MAX_CODEBOOK: u32 = 256;

/// Index of the codebook value nearest to `weight`; a tie goes to the lower index (strict <).
/// Only the first 256 entries are looked at, so the index always fits a u8 ticket; an empty
/// codebook gives 0.
pub fn nearest(codebook: &[f32], weight: f32) -> u8 {
    let mut best = 0usize;
    let mut bd = f32::INFINITY;
    for (i, &c) in codebook.iter().take(MAX_CODEBOOK as usize).enumerate() {
        let d = (c - weight).abs();
        if d < bd { bd = d; best = i; }
    }
    best as u8
}

/// `nearest` for every weight, in order.
pub fn quantize(codebook: &[f32], weights: &[f32]) -> alloc::vec::Vec<u8> {
    weights.iter().map(|&w| nearest(codebook, w)).collect()
}

/// `levels` evenly spaced values from `lo` to `hi`, both ends included (one level gives `lo`).
/// `levels` is capped at 256, the most a u8 ticket can index.
pub fn codebook_uniform(lo: f32, hi: f32, levels: u32) -> alloc::vec::Vec<f32> {
    let levels = levels.min(MAX_CODEBOOK);
    if levels <= 1 { return (0..levels).map(|_| lo).collect(); }
    let step = (hi - lo) / (levels - 1) as f32;
    (0..levels).map(|i| if i == levels - 1 { hi } else { lo + step * i as f32 }).collect()
}

/// Lloyd's iteration (k-means in one dimension): starts from the uniform codebook over the
/// weights' range, `rounds` rounds of assign-to-nearest then move each level to its weights'
/// mean (in f64). A level with no weights keeps its value. Deterministic; sorted ascending.
/// `levels` is capped at 256, the most a u8 ticket can index; 0 levels give an empty codebook.
pub fn codebook_lloyd(weights: &[f32], levels: u32, rounds: u32) -> alloc::vec::Vec<f32> {
    let levels = levels.min(MAX_CODEBOOK);
    let lo = weights.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (lo, hi) = if weights.is_empty() { (0.0, 0.0) } else { (lo, hi) };
    let mut cb = codebook_uniform(lo, hi, levels);
    if cb.is_empty() { return cb; }
    for _ in 0..rounds {
        let mut sum = alloc::vec![0f64; cb.len()];
        let mut cnt = alloc::vec![0u64; cb.len()];
        for &w in weights {
            let k = nearest(&cb, w) as usize;
            sum[k] += w as f64;
            cnt[k] += 1;
        }
        for k in 0..cb.len() {
            if cnt[k] > 0 { cb[k] = (sum[k] / cnt[k] as f64) as f32; }
        }
        cb.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    }
    cb
}

/// The shared order: product j into accumulator j mod k (k = 1, 2 or 4; anything else is 1),
/// each starting at +0.0, then acc0, acc0 + acc1, or (acc0 + acc1) + (acc2 + acc3).
/// The caller makes sure `x.len() >= n`.
fn sum_in_order(n: usize, w: &dyn Fn(usize) -> f32, x: &[f32], accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> f32 {
    let k = if matches!(accumulators, 2 | 4) { accumulators as usize } else { 1 };
    let mut acc = [0.0f32; 4];
    for j in 0..n { acc[j % k] = fma(w(j), x[j], acc[j % k]); }
    match k { 1 => acc[0], 2 => acc[0] + acc[1], _ => (acc[0] + acc[1]) + (acc[2] + acc[3]) }
}

/// What a ticket kernel must give for one row: codebook[ticket j] * x[j] for j in 0..n, in the
/// order of `row_sum_plain`. `row_bags` holds the row's bags, four words each: at least
/// `row_words(n)` words; `codebook` needs `levels` entries and `x` at least n values.
pub fn row_sum(layout: &Layout, row_bags: &[u32], n: u32, codebook: &[f32], x: &[f32], accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> Result<f32, Error> {
    check(layout)?;
    let needed = row_words_of(layout, n) as usize;
    if row_bags.len() < needed {
        return Err(Error::TooFewWords { needed, given: row_bags.len() });
    }
    let lv = levels_of(layout) as usize;
    if codebook.len() < lv {
        return Err(Error::Codebook { needed: lv, given: codebook.len() });
    }
    if x.len() < n as usize {
        return Err(Error::TooFewValues { needed: n as usize, given: x.len() });
    }
    let bw = bag_weights_of(layout);
    let w = |j: usize| {
        let (b, p) = (j as u32 / bw, j as u32 % bw);
        let s = (b * 4) as usize;
        let bag = [row_bags[s], row_bags[s + 1], row_bags[s + 2], row_bags[s + 3]];
        codebook[ticket_of(layout, &bag, p) as usize]
    };
    Ok(sum_in_order(n as usize, &w, x, accumulators, fma))
}

/// The same order over plain weights; with the decoded weights it gives `row_sum`'s bits.
/// `x` needs at least `weights.len()` values.
pub fn row_sum_plain(weights: &[f32], x: &[f32], accumulators: u8, fma: &dyn Fn(f32, f32, f32) -> f32) -> Result<f32, Error> {
    if x.len() < weights.len() {
        return Err(Error::TooFewValues { needed: weights.len(), given: x.len() });
    }
    Ok(sum_in_order(weights.len(), &|j| weights[j], x, accumulators, fma))
}

/// How far one result vector is from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loss { pub max_abs: f32, pub rms: f32, pub relative_rms: f32 }

/// Square root by Newton's iteration (core has none); 0 for v <= 0.
fn sqrt(v: f64) -> f64 {
    if v <= 0.0 { return 0.0; }
    let mut r = if v > 1.0 { v } else { 1.0 };
    for _ in 0..200 {
        let n = 0.5 * (r + v / r);
        if n >= r { break; }
        r = n;
    }
    r
}

/// Largest absolute difference, root mean square of the differences, and that divided by the
/// root mean square of `exact` (0 when that is 0). Computed in f64 over the common length.
pub fn loss(exact: &[f32], approximate: &[f32]) -> Loss {
    let n = exact.len().min(approximate.len());
    let (mut mx, mut sd, mut se) = (0f64, 0f64, 0f64);
    for i in 0..n {
        let d = (exact[i] as f64 - approximate[i] as f64).abs();
        if d > mx { mx = d; }
        sd += d * d;
        se += exact[i] as f64 * exact[i] as f64;
    }
    let c = if n == 0 { 1.0 } else { n as f64 };
    let (rms, re) = (sqrt(sd / c), sqrt(se / c));
    Loss { max_abs: mx as f32, rms: rms as f32, relative_rms: if re == 0.0 { 0.0 } else { (rms / re) as f32 } }
}
