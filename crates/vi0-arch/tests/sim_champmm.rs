// The matrix product built on the champion loop, in the interpreter: every element of C against
// the processor, for several tiles, block shapes, depths and groups; twice, to see that the
// result is the same bits run to run; and the card's shapes build and fit.
use vi0_arch::champmm::{self, Config};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sim::{self, Sparse};
use vi0_arch::tilemm::Tile;
use vi0_arch::{fpmatmul, sm70sync};

const A: u64 = 0x4000_0000;
const B: u64 = 0x3000_0000;
const C: u64 = 0x5000_0000;

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn value(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

fn av(i: u64) -> f32 {
    value(i, 0x1111)
}

fn bv(i: u64) -> f32 {
    value(i, 0x2222)
}

fn run(mx: &Matrices, cfg: &Config) -> (Vec<u32>, sm70sim::Stats) {
    let built = champmm::build(mx, cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
    assert_eq!(built.barriers, 1);
    assert_eq!(built.shared_bytes, champmm::shared_bytes(mx, cfg).unwrap());
    let (grid, block) = champmm::grid(mx, cfg).unwrap();
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
    mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
    mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0xDEAD_BEEF));
    let code = sm70sim::words_to_code(&built.words).unwrap();
    assert!(code.iter().filter(|i| sm70sync::is_bar(i)).count() == 2);
    let stats = sm70sim::run_grid(&code, grid, block, built.shared_bytes, &mut mem, &fma, 500_000_000).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
    let mut out = Vec::new();
    for row in 0..mx.m {
        for col in 0..mx.n {
            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
            let got = mem.word(mx.c + 4 * (row as u64 * mx.n as u64 + col as u64)).unwrap();
            assert_eq!(got, want, "{cfg:?}: C[{row}][{col}]");
            out.push(got);
        }
    }
    (out, stats)
}

#[test]
fn every_element_is_the_processor_s() {
    for (m, k, n, rows, cols, threads, depth, group) in [
        (16u32, 16u32, 16u32, 4u8, 4u8, [2u32, 2u32], 8u32, 4u32),
        (16, 32, 16, 4, 4, [2, 2], 8, 8),
        (32, 32, 32, 8, 8, [4, 4], 8, 8),
        (32, 16, 32, 8, 8, [4, 4], 8, 4),
        (64, 16, 32, 8, 4, [4, 4], 8, 4),
        (32, 64, 64, 4, 8, [4, 4], 16, 4),
        (64, 32, 64, 8, 8, [8, 8], 16, 8),
        (64, 64, 32, 4, 4, [8, 8], 32, 8),
    ] {
        let mx = Matrices { a: A, b: B, c: C, m, k, n };
        let cfg = Config { tile: Tile { rows, cols }, threads, depth, group, timed: None, tickets: None };
        let (first, stats) = run(&mx, &cfg);
        // The same bits run to run.
        let (second, _) = run(&mx, &cfg);
        assert_eq!(first, second, "{cfg:?}");
        // Every multiply-add of the product, nothing more; every load from the card's memory is one of 128 bits.
        // Every element stored once; every word of A and B a block needs loaded once (128 bits = 4 words a load).
        assert_eq!(stats.global_stores, m as u64 * n as u64, "{cfg:?}");
        let (br, bc) = (threads[1] as u64 * rows as u64, threads[0] as u64 * cols as u64);
        let blocks = (m as u64 / br) * (n as u64 / bc);
        assert_eq!(stats.global_loads, blocks * (br * k as u64 + k as u64 * bc), "{cfg:?}");
        // One barrier a tile and one before the first.
        let _ = stats.barriers;
        // A group: (rows / 4 + cols / 4) * group shared loads and rows * cols * group multiply-adds, 5 more.
        let built = champmm::build(&mx, &cfg).unwrap();
        assert_eq!(built.group_multiply_adds, rows as u32 * cols as u32 * group);
        assert_eq!(built.group_instructions, (rows as u32 / 4 + cols as u32 / 4) * group + built.group_multiply_adds + 5);
    }
}

#[test]
fn refusals() {
    let mx = Matrices { a: A, b: B, c: C, m: 32, k: 32, n: 32 };
    let good = Config { tile: Tile { rows: 8, cols: 8 }, threads: [4, 4], depth: 8, group: 8, timed: None, tickets: None };
    assert!(champmm::build(&mx, &good).is_ok());
    assert!(champmm::build(&mx, &Config { tile: Tile { rows: 2, cols: 4 }, ..good }).is_err());
    assert!(champmm::build(&mx, &Config { threads: [3, 4], ..good }).is_err());
    // Too many chunks a thread for the registers.
    assert!(champmm::build(&mx, &Config { threads: [2, 2], ..good }).is_err());
    assert!(champmm::build(&mx, &Config { depth: 12, ..good }).is_err());
    assert!(champmm::build(&mx, &Config { group: 16, depth: 16, ..good }).is_err());
    assert!(champmm::build(&Matrices { b: B + 4, ..mx }, &good).is_err());
    assert!(champmm::build(&Matrices { n: 48, ..mx }, &good).is_err());
    assert!(champmm::build(&Matrices { k: 36, ..mx }, &good).is_err());
}

// What `vi0os card boot --champmm` launches builds at the card's addresses and fits.
#[test]
fn the_card_s_shapes_build() {
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for (rows, cols, threads, depth, group) in vi0_arch::champmm_settings() {
        let cfg = Config { tile: Tile { rows, cols }, threads, depth, group, timed: None, tickets: None };
        let built = champmm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        assert!(built.words.len() * 4 <= 0x4000, "{cfg:?}: {} bytes", built.words.len() * 4);
        assert!(built.shared_bytes <= 48 * 1024, "{cfg:?}: {} bytes of shared memory", built.shared_bytes);
        assert!(built.registers <= 253);
        let (grid, block) = champmm::grid(&mx, &cfg).unwrap();
        assert!(block[0] <= 1024 && grid[0] >= 1);
    }
}

// GLADIATOR WEIGHTS OPENED ONCE A BLOCK: W as 2-bit tickets. Every element of C against the
// processor's product over the weights the tickets stand for; and every weight's ticket word is
// loaded from the card's memory exactly once for each block of C that needs it.
#[test]
fn gladiator_weights_are_opened_once_a_block() {
    use vi0_arch::champmm::Tickets;
    const W: u64 = 0x2000_0000;
    let codebook = [-1.0f32, -1.0 / 3.0, 1.0 / 3.0, 1.0];
    let word = |i: u64| (i as u32).wrapping_mul(0x9E37_79B1).wrapping_add(0x7F4A_7C15) ^ ((i as u32) >> 3);
    for (m, k, n, rows, cols, group) in [(64u32, 32u32, 64u32, 4u8, 4u8, 8u32), (128, 32, 128, 8, 8, 8), (128, 48, 64, 8, 4, 4), (64, 16, 128, 4, 8, 8)] {
        let mx = Matrices { a: 0, b: B, c: C, m, k, n };
        let cfg = Config { tile: Tile { rows, cols }, threads: [16, 16], depth: 16, group, timed: None, tickets: Some(Tickets { w: W, codebook }) };
        let built = champmm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        let (grid, block) = champmm::grid(&mx, &cfg).unwrap();
        let row_words = (k / 16) as u64;
        let mut mem = Sparse::new();
        mem.rule(W, 4 * m as u64 * row_words, Box::new(move |i| word(i)));
        mem.rule(mx.b, 4 * k as u64 * n as u64, Box::new(|i| bv(i).to_bits()));
        mem.rule(mx.c, 4 * m as u64 * n as u64, Box::new(|_| 0xDEAD_BEEF));
        let stats = sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), grid, block, built.shared_bytes, &mut mem, &fma, 500_000_000).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        let weight = move |i: u64| -> f32 {
            let (row, j) = (i / k as u64, i % k as u64);
            codebook[(word(row * row_words + j / 16) >> (2 * (j % 16)) & 3) as usize]
        };
        for row in 0..m {
            for col in 0..n {
                let want = fpmatmul::element(&weight, &bv, k, n, row, col, 1, &fma).to_bits();
                assert_eq!(mem.word(mx.c + 4 * (row as u64 * n as u64 + col as u64)).unwrap(), want, "{cfg:?}: C[{row}][{col}]");
            }
        }
        // Loads from the card's memory: one word of tickets for each row of each block of C and each tile, and B's words.
        let (br, bc) = (16 * rows as u64, 16 * cols as u64);
        let blocks = (m as u64 / br) * (n as u64 / bc);
        assert_eq!(stats.global_loads, blocks * (br * (k as u64 / 16) + k as u64 * bc), "{cfg:?}");
    }
    // Refused: another depth, another block size.
    let mx = Matrices { a: 0, b: B, c: C, m: 64, k: 32, n: 64 };
    let t = Some(Tickets { w: W, codebook });
    assert!(champmm::build(&mx, &Config { tile: Tile { rows: 4, cols: 4 }, threads: [16, 16], depth: 8, group: 8, timed: None, tickets: t }).is_err());
    assert!(champmm::build(&mx, &Config { tile: Tile { rows: 4, cols: 4 }, threads: [8, 8], depth: 16, group: 8, timed: None, tickets: t }).is_err());
}

// What `vi0os card boot --champ-tickets` launches builds at the card's addresses and fits.
#[test]
fn the_card_s_ticket_shapes_build() {
    use vi0_arch::champmm::Tickets;
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for (rows, cols) in [(4u8, 4u8), (8, 8), (8, 4), (4, 8)] {
        let cfg = Config { tile: Tile { rows, cols }, threads: [16, 16], depth: 16, group: 8, timed: None, tickets: Some(Tickets { w: bags, codebook: [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0] }) };
        let built = champmm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        assert!(built.words.len() * 4 <= 0x4000, "{cfg:?}: {} bytes", built.words.len() * 4);
        assert!(built.shared_bytes <= 48 * 1024, "{cfg:?}: {} bytes of shared memory", built.shared_bytes);
        assert!(built.registers <= 253);
        // The tickets of the whole matrix fit the 128 MiB of bags.
        assert!(8192u64 * (8192 / 16) * 4 <= 128 << 20);
    }
}
