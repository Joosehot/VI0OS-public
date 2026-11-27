// The lossless gladiator format: what comes out must be what went in, every bit, for every
// kind of weights; and a row's sum over the decoded weights must be the uncompressed one's.
use vi0_arch::lossless::{self, Packed};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        self.next() as f32 / 4_294_967_296.0
    }
}

// Test weights of a bell shape around 0 (a sum of 12 uniform numbers), as BF16.
fn bell(count: usize, spread: f32, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..count).map(|_| {
        let s: f32 = (0..12).map(|_| r.unit()).sum::<f32>() - 6.0;
        ((s * spread).to_bits() >> 16) as u16
    }).collect()
}

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn exact(weights: &[u16], m: u32, n: u32, what: &str) -> Packed {
    let packed = lossless::encode(weights, m, n).unwrap_or_else(|e| panic!("{what}: {e}"));
    let back = lossless::decode(&packed).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(back.len(), weights.len(), "{what}");
    for (i, (a, b)) in weights.iter().zip(&back).enumerate() {
        assert_eq!(a, b, "{what}: weight {i} came back as {b:#06x}, it was {a:#06x}");
    }
    // The code: no length above the limit, the Kraft sum at most 1.
    let kraft: u64 = packed.lengths.iter().filter(|l| **l > 0).map(|l| 1u64 << (lossless::MAX_LEN - *l as u32)).sum();
    assert!(packed.lengths.iter().all(|l| *l as u32 <= lossless::MAX_LEN), "{what}");
    assert!(kraft <= 1 << lossless::MAX_LEN, "{what}: Kraft sum {kraft}");
    assert_eq!(packed.table.len(), lossless::TABLE_WORDS);
    // Rows start at word boundaries and decode alone.
    assert_eq!(packed.row_offsets.len(), m as usize + 1);
    assert!(packed.row_offsets.windows(2).all(|p| p[0] <= p[1]));
    assert_eq!(packed.row_offsets[m as usize] as usize + 2, packed.stream.len());
    for row in [0, m / 2, m - 1] {
        assert_eq!(lossless::decode_row(&packed, row).unwrap(), weights[(row * n) as usize..((row + 1) * n) as usize], "{what}: row {row}");
    }
    packed
}

#[test]
fn bell_shaped_weights_come_back_every_bit_and_take_about_11_bits() {
    let (m, n) = (64u32, 256u32);
    let w = bell((m * n) as usize, 0.02, 1);
    let packed = exact(&w, m, n, "bell");
    let bits = lossless::bits_per_weight(&packed);
    assert!(bits < 12.5 && bits > 8.0, "{bits} bits a weight");
    // The limited code is within 2 % of the entropy bound + 1 bit is too loose a claim: compare
    // with the exponents' entropy directly (a Huffman code is within 1 bit of it; here far closer).
    let mut counts = [0u64; 256];
    for v in &w {
        counts[lossless::split(*v).1 as usize] += 1;
    }
    let total = w.len() as f64;
    let entropy: f64 = counts.iter().filter(|c| **c > 0).map(|c| { let p = *c as f64 / total; -p * p.log2() }).sum();
    let mean_len: f64 = counts.iter().zip(&packed.lengths).map(|(c, l)| *c as f64 * *l as f64).sum::<f64>() / total;
    assert!(mean_len >= entropy - 1e-9 && mean_len < entropy + 0.5, "mean code length {mean_len}, entropy {entropy}");
}

#[test]
fn hard_distributions_come_back_every_bit() {
    // All equal.
    exact(&vec![0x3F80u16; 32 * 64], 32, 64, "all equal");
    // Every exponent equally often: 8 bits each.
    let uniform: Vec<u16> = (0..256u32 * 64).map(|i| (((i % 256) << 7) | (i * 37 % 128) | ((i / 3 % 2) << 15)) as u16).collect();
    let p = exact(&uniform, 256, 64, "uniform exponents");
    assert!(p.lengths.iter().all(|l| *l == 8));
    // Very skewed over 200 exponents: an unlimited Huffman code would pass 12 bits.
    let mut skew: Vec<u16> = Vec::new();
    let mut r = Rng(9);
    for e in 0..200u32 {
        let count = 1usize << (e / 8).min(13);
        for _ in 0..count {
            skew.push(((e << 7) | (r.next() & 0x7F) | ((r.next() & 1) << 15)) as u16);
        }
    }
    while skew.len() % 64 != 0 {
        skew.push(0x3F00);
    }
    // Shuffle so that rows are mixed.
    for i in (1..skew.len()).rev() {
        let j = r.next() as usize % (i + 1);
        skew.swap(i, j);
    }
    let m = (skew.len() / 64) as u32;
    let p = exact(&skew, m, 64, "skewed");
    assert!(p.lengths.iter().any(|l| *l as u32 == lossless::MAX_LEN));
    // Every value of 16 bits somewhere.
    let all: Vec<u16> = (0..65536u32).map(|v| v as u16).collect();
    exact(&all, 1024, 64, "every 16-bit value");
}

#[test]
fn a_row_s_sum_is_the_uncompressed_one_s_bit_for_bit() {
    let (m, n) = (16u32, 128u32);
    let w = bell((m * n) as usize, 0.05, 3);
    let packed = lossless::encode(&w, m, n).unwrap();
    let mut r = Rng(4);
    let x: Vec<f32> = (0..n).map(|_| r.unit() * 2.0 - 1.0).collect();
    for acc in [1u8, 2, 4] {
        for row in 0..m {
            let a = lossless::row_sum(&packed, row, &x, acc, &fma).unwrap().to_bits();
            let b = lossless::row_sum_uncompressed(&w[(row * n) as usize..((row + 1) * n) as usize], &x, acc, &fma).unwrap().to_bits();
            assert_eq!(a, b, "row {row}, {acc} accumulators");
        }
    }
}

#[test]
fn a_damaged_stream_never_panics() {
    let (m, n) = (8u32, 64u32);
    let w = bell((m * n) as usize, 0.02, 5);
    let mut packed = lossless::encode(&w, m, n).unwrap();
    for i in 0..packed.stream.len() {
        packed.stream[i] ^= 0xA5A5_5A5A;
        let _ = lossless::decode(&packed);
        packed.stream[i] ^= 0xA5A5_5A5A;
    }
    assert_eq!(lossless::decode(&packed).unwrap(), w);
}
