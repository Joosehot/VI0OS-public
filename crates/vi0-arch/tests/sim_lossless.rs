// The BF16 kernels in the interpreter: the uncompressed product and the lossless gladiator must
// store, for every row, exactly the processor's word, and exactly each other's. One different
// bit fails.
use vi0_arch::bf16mv::{self, Lossless};
use vi0_arch::lossless;
use vi0_arch::sm70sim::{self, Sparse};
use vi0_arch::ticketbase::{self, Product};

const STREAM: u64 = 0x2000_0000;
const OFFSETS: u64 = 0x2800_0000;
const TABLE: u64 = 0x2900_0000;
const PLANE: u64 = 0x3000_0000;
const W: u64 = 0x3800_0000;
const X: u64 = 0x4000_0000;
const Y: u64 = 0x5000_0000;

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

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn bell(count: usize, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..count).map(|_| (((0..12).map(|_| r.unit()).sum::<f32>() - 6.0) * 0.05).to_bits() >> 16).map(|v| v as u16).collect()
}

fn check(weights: &[u16], m: u32, n: u32, what: &str) {
    let mut r = Rng(77);
    let x: Vec<f32> = (0..n).map(|_| r.unit() * 2.0 - 1.0).collect();
    let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
    let packed = lossless::encode(weights, m, n).unwrap();
    let (g, b) = ticketbase::grid(m, 4).unwrap();
    for acc in [1u8, 2, 4] {
        // Uncompressed.
        let p = Product { w: W, x: X, y: Y, m, n };
        let plain = bf16mv::plain(&p, 4, acc).unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut pm = Sparse::new();
        pm.fill(W, &bf16mv::pack_bf16(weights));
        pm.fill(X, &xb);
        pm.rule(Y, 4 * m as u64, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&plain.kernel.words).unwrap(), g, b, plain.shared_bytes, &mut pm, &fma, 50_000_000).unwrap_or_else(|e| panic!("{what}, plain: {e}"));
        // Lossless.
        let l = Lossless { stream: STREAM, offsets: OFFSETS, table: TABLE, plane: PLANE, x: X, y: Y, m, n };
        let kernel = bf16mv::lossless(&l, packed.stream.len() as u32, 4, acc).unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut lm = Sparse::new();
        lm.fill(STREAM, &packed.stream);
        lm.fill(OFFSETS, &packed.row_offsets);
        lm.fill(TABLE, &packed.table);
        lm.fill(PLANE, &packed.plane);
        lm.fill(X, &xb);
        lm.rule(Y, 4 * m as u64, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&kernel.kernel.words).unwrap(), g, b, kernel.shared_bytes, &mut lm, &fma, 50_000_000).unwrap_or_else(|e| panic!("{what}, lossless: {e}"));
        for row in 0..m {
            let want = lossless::row_sum_uncompressed(&weights[(row * n) as usize..((row + 1) * n) as usize], &x, acc, &fma).unwrap().to_bits();
            assert_eq!(lossless::row_sum(&packed, row, &x, acc, &fma).unwrap().to_bits(), want, "{what}: the format's own row sum, row {row}");
            let got_plain = pm.word(Y + 4 * row as u64).unwrap();
            let got_lossless = lm.word(Y + 4 * row as u64).unwrap();
            assert_eq!(got_plain, want, "{what}: uncompressed kernel, {acc} accumulators, row {row}");
            assert_eq!(got_lossless, want, "{what}: lossless kernel, {acc} accumulators, row {row}");
            assert_eq!(got_lossless, got_plain, "{what}: the two kernels differ, row {row}");
        }
    }
}

#[test]
fn bell_shaped_weights() {
    check(&bell(8 * 64, 1), 8, 64, "bell");
    check(&bell(16 * 256, 2), 16, 256, "bell, longer rows");
}

#[test]
fn every_exponent_equally_often() {
    let w: Vec<u16> = (0..8u32 * 256).map(|i| ((((i * 7 + i / 256) % 256) << 7) | (i * 37 % 128) | ((i / 3 % 2) << 15)) as u16).collect();
    check(&w, 8, 256, "uniform exponents");
}

#[test]
fn all_weights_equal_and_a_skew_with_long_codes() {
    check(&vec![0xBF40u16; 8 * 64], 8, 64, "all equal");
    let mut r = Rng(9);
    let mut w: Vec<u16> = Vec::new();
    for e in 0..120u32 {
        for _ in 0..(1usize << (e / 10).min(11)) {
            w.push(((e + 60) << 7 | (r.next() & 0x7F) | (r.next() & 1) << 15) as u16);
        }
    }
    w.truncate(w.len() / 256 * 256);
    for i in (1..w.len()).rev() {
        let j = r.next() as usize % (i + 1);
        w.swap(i, j);
    }
    let m = (w.len() / 64) as u32;
    check(&w, m, 64, "skewed");
}

// As `vi0os card boot --lossless-one` makes its weights: the sign-and-mantissa bytes are words
// by a rule (made on the card), the exponents come from the host. The coded plane must then be
// exactly the rule's words, and the kernel must build at the card's addresses.
#[test]
fn the_card_s_lossless_run_builds_and_its_plane_is_the_rule_s_words() {
    let rule = ticketbase::WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
    let (m, n) = (64u32, 256u32);
    let mut r = Rng(5);
    let weights: Vec<u16> = (0..(m * n) as usize).map(|i| {
        let sum: f32 = (0..12).map(|_| r.unit()).sum::<f32>() - 6.0;
        let exponent = (((sum * 0.05).to_bits() >> 23) & 0xFF) as u8;
        lossless::join((ticketbase::word(&rule, (i / 4) as u64) >> (8 * (i % 4))) as u8, exponent)
    }).collect();
    let packed = lossless::encode(&weights, m, n).unwrap();
    for (i, w) in packed.plane.iter().enumerate() {
        assert_eq!(*w, ticketbase::word(&rule, i as u64), "plane word {i}");
    }
    assert_eq!(lossless::decode(&packed).unwrap(), weights);
    let bits = lossless::bits_per_weight(&packed);
    assert!(bits > 8.0 && bits < 13.0, "{bits}");
    // The card's addresses: the plane in the bags' region, the offsets and the table in the 4096 set, the stream, x and y in the 8192 set.
    let plane = 0x1fc0_3000u64 + 8 * 4096;
    let side = plane + (128 << 20);
    let stream = side + 6 * (64 << 20);
    let l = Lossless { stream, offsets: side, table: side + (1 << 20), plane, x: stream + (256 << 20), y: stream + 2 * (256 << 20), m: 8192, n: 8192 };
    let built = bf16mv::lossless(&l, 8192 * 8192 / 8, 256, 4).unwrap();
    assert!(built.kernel.words.len() * 4 <= 0x4000, "{} bytes", built.kernel.words.len() * 4);
}
