// The decode kernels (y = W x) in the interpreter, every row against the processor: the plain
// product and the 2-bit and 4-bit gladiators ran right on the card (runs 31 to 33), so this also
// checks the interpreter; the 8-bit gladiator has not run on the card.
use vi0_arch::bags::{self, Layout};
use vi0_arch::sm70sim::{self, Sparse};
use vi0_arch::ticketbase::{self, Product, WordRule};
use vi0_arch::{ticketmv, ticketmv8};

const W: u64 = 0x2000_0000;
const WP: u64 = 0x6000_0000;
const X: u64 = 0x3000_0000;
const Y: u64 = 0x5000_0000;
const RULE: WordRule = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn xv(j: u64) -> f32 {
    ((j as u32).wrapping_mul(0x85EB_CA6B) >> 8) as f32 / 16_777_216.0 * 3.0 - 1.5
}

fn memory(m: u32, n: u32) -> Sparse {
    let mut mem = Sparse::new();
    mem.rule(W, 4 * m as u64 * n as u64, Box::new(|i| ticketbase::word(&RULE, i)));
    mem.rule(X, 4 * n as u64, Box::new(|j| xv(j).to_bits()));
    mem.rule(Y, 4 * m as u64, Box::new(|_| 0xDEAD_BEEF));
    mem
}

fn row_bags(row: u32, row_words: u32) -> Vec<u32> {
    (0..row_words as u64).map(|w| ticketbase::word(&RULE, row as u64 * row_words as u64 + w)).collect()
}

#[test]
fn the_gladiators_of_2_and_4_bits() {
    let (m, n) = (8u32, 128u32);
    let x: Vec<f32> = (0..n as u64).map(xv).collect();
    for bits in [2u8, 4] {
        let layout = Layout { ticket_bits: bits };
        let codebook = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).unwrap());
        let rw = bags::row_words(&layout, n).unwrap();
        for acc in [1u8, 2, 4] {
            let p = Product { w: W, x: X, y: Y, m, n };
            let built = ticketmv::build(&layout, ticketmv::Way::Booth, &p, &codebook, 4, acc).unwrap();
            let (g, b) = ticketbase::grid(m, 4).unwrap();
            let mut mem = memory(m, n);
            sm70sim::run_grid(&sm70sim::words_to_code(&built.kernel.words).unwrap(), g, b, built.shared_bytes, &mut mem, &fma, 10_000_000).unwrap();
            for row in 0..m {
                let want = bags::row_sum(&layout, &row_bags(row, rw), n, &codebook, &x, acc, &fma).unwrap().to_bits();
                assert_eq!(mem.word(Y + 4 * row as u64).unwrap(), want, "{bits} bits, {acc} accumulators, row {row}");
            }
        }
    }
}

#[test]
fn the_gladiator_of_8_bits_and_the_plain_product_on_its_weights() {
    let (m, n) = (8u32, 64u32);
    let x: Vec<f32> = (0..n as u64).map(xv).collect();
    let codebook = bags::codebook_uniform(-1.0, 1.0, 256);
    let rw = ticketmv8::row_words(n).unwrap();
    // The weights of every row, decoded by hand: ticket p of a bag is byte p.
    let weights = |row: u32| -> Vec<f32> {
        let words = row_bags(row, rw);
        (0..n).map(|j| codebook[(words[(j / 4) as usize] >> (8 * (j % 4)) & 0xFF) as usize]).collect()
    };
    for acc in [1u8, 2, 4] {
        let p = Product { w: W, x: X, y: Y, m, n };
        let built = ticketmv8::build(&p, &codebook, 4, acc).unwrap();
        let (g, b) = ticketbase::grid(m, 4).unwrap();
        let mut mem = memory(m, n);
        sm70sim::run_grid(&sm70sim::words_to_code(&built.kernel.words).unwrap(), g, b, built.shared_bytes, &mut mem, &fma, 10_000_000).unwrap();
        // The plain product over the same weights written as floats.
        let plain = ticketbase::plain(&Product { w: WP, ..p }, 4, acc).unwrap();
        let mut pmem = Sparse::new();
        for row in 0..m {
            let bits: Vec<u32> = weights(row).iter().map(|v| v.to_bits()).collect();
            pmem.fill(WP + 4 * row as u64 * n as u64, &bits);
        }
        pmem.rule(X, 4 * n as u64, Box::new(|j| xv(j).to_bits()));
        pmem.rule(Y, 4 * m as u64, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&plain.kernel.words).unwrap(), g, b, plain.shared_bytes, &mut pmem, &fma, 10_000_000).unwrap();
        for row in 0..m {
            let want = bags::row_sum_plain(&weights(row), &x, acc, &fma).unwrap().to_bits();
            assert_eq!(ticketmv8::row_sum(&row_bags(row, rw), n, &codebook, &x, acc, &fma).unwrap().to_bits(), want, "row_sum, {acc} accumulators, row {row}");
            assert_eq!(mem.word(Y + 4 * row as u64).unwrap(), want, "8 bits, {acc} accumulators, row {row}");
            assert_eq!(pmem.word(Y + 4 * row as u64).unwrap(), want, "plain, {acc} accumulators, row {row}");
        }
    }
}

// What `vi0os card boot --decode` launches must build at the card's addresses and fit a code slot.
#[test]
fn the_card_s_decode_benchmark_builds() {
    let bags_at = 0x1fc0_3000u64 + 8 * 4096;
    let small = bags_at + (128 << 20);
    let large = small + 6 * (64 << 20);
    for (d, x, bytes) in [(4096u32, small, 64u64 << 20), (8192, large, 256 << 20)] {
        let p = Product { w: bags_at, x, y: x + 2 * bytes, m: d, n: d };
        assert!(ticketbase::plain(&Product { w: x + bytes, ..p }, 256, 4).unwrap().kernel.words.len() * 4 <= 0x4000);
        for bits in [2u8, 4] {
            let layout = Layout { ticket_bits: bits };
            let cb = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).unwrap());
            assert!(ticketmv::build(&layout, ticketmv::Way::Booth, &p, &cb, 256, 4).unwrap().kernel.words.len() * 4 <= 0x4000);
            assert!(4 * d as u64 * bags::row_words(&layout, d).unwrap() as u64 <= 128 << 20);
        }
        let b8 = ticketmv8::build(&p, &bags::codebook_uniform(-1.0, 1.0, 256), 256, 4).unwrap();
        assert!(b8.kernel.words.len() * 4 <= 0x4000, "{} bytes", b8.kernel.words.len() * 4);
        assert!(4 * d as u64 * ticketmv8::row_words(d).unwrap() as u64 <= 128 << 20);
        ticketbase::grid(d, 256).unwrap();
    }
}
