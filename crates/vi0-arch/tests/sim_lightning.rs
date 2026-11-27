// The Lightning product in the interpreter: every element of C against the processor, with and
// without the work queue, for several shapes of tile, workers, fetchers and depth.
use vi0_arch::fpkernels::Matrices;
use vi0_arch::lightmm::{self, Config};
use vi0_arch::sm70sim::{self, Memory, Sparse};
use vi0_arch::tilemm::Tile;
use vi0_arch::{fpmatmul, sm70sync};

const A: u64 = 0x4000_0000;
const B: u64 = 0x3000_0000;
const C: u64 = 0x5000_0000;
const QUEUE: u64 = 0x2000_0000;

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

fn run(mx: &Matrices, cfg: &Config, persistent_blocks: u32, what: &str) -> sm70sim::Stats {
    let built = lightmm::build(mx, cfg).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(built.barriers, 1);
    let (grid, block) = lightmm::grid(mx, cfg, persistent_blocks).unwrap();
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
    mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
    mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0xDEAD_BEEF));
    if let Some(q) = cfg.queue {
        mem.fill(q, &[0]);
    }
    let code = sm70sim::words_to_code(&built.words).unwrap();
    let stats = sm70sim::run_grid(&code, grid, block, built.shared_bytes, &mut mem, &fma, 200_000_000).unwrap_or_else(|e| panic!("{what}: {e}"));
    for row in 0..mx.m {
        for col in 0..mx.n {
            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
            let got = mem.word(mx.c + 4 * (row as u64 * mx.n as u64 + col as u64)).unwrap();
            assert_eq!(got, want, "{what}: C[{row}][{col}]");
        }
    }
    if let Some(q) = cfg.queue {
        let items = lightmm::items(mx, cfg).unwrap();
        assert_eq!(mem.load(q).unwrap(), items + persistent_blocks, "{what}: the queue's counter after the run");
    }
    assert!(code.iter().filter(|i| sm70sync::is_bar(i)).count() >= 2, "{what}");
    stats
}

#[test]
fn small_with_and_without_the_queue() {
    let mx = Matrices { a: A, b: B, c: C, m: 8, k: 16, n: 16 };
    let cfg = Config { tile: Tile { rows: 2, cols: 4 }, workers: [2, 2], fetchers: 2, depth: 8, queue: None, wide: false };
    let stats = run(&mx, &cfg, 1, "small");
    assert_eq!(stats.multiply_adds >= 8 * 16 * 16, true);
    run(&mx, &Config { queue: Some(QUEUE), ..cfg }, 2, "small, queue");
    run(&mx, &Config { queue: Some(QUEUE), ..cfg }, 1, "small, queue, one block");
}

#[test]
fn a_tile_of_4_x_4_with_eight_fetchers() {
    let mx = Matrices { a: A, b: B, c: C, m: 16, k: 32, n: 32 };
    let cfg = Config { tile: Tile { rows: 4, cols: 4 }, workers: [4, 2], fetchers: 8, depth: 16, queue: None, wide: false };
    run(&mx, &cfg, 1, "4x4");
    run(&mx, &Config { queue: Some(QUEUE), ..cfg }, 3, "4x4, queue");
}

#[test]
fn a_tile_of_8_x_8() {
    let mx = Matrices { a: A, b: B, c: C, m: 16, k: 16, n: 32 };
    let cfg = Config { tile: Tile { rows: 8, cols: 8 }, workers: [2, 1], fetchers: 4, depth: 8, queue: None, wide: false };
    run(&mx, &cfg, 1, "8x8");
    run(&mx, &Config { queue: Some(QUEUE), ..cfg }, 2, "8x8, queue");
}

#[test]
fn many_tiles_deep_and_many_items() {
    // 4 tiles of depth 4, and 8 x 4 blocks of C: both buffers are used many times.
    let mx = Matrices { a: A, b: B, c: C, m: 32, k: 16, n: 32 };
    let cfg = Config { tile: Tile { rows: 1, cols: 4 }, workers: [2, 4], fetchers: 2, depth: 4, queue: None, wide: false };
    run(&mx, &cfg, 1, "deep");
    run(&mx, &Config { queue: Some(QUEUE), ..cfg }, 5, "deep, queue");
}

// The shape meant for the card builds and fits.
#[test]
fn the_card_s_shape_builds() {
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for (rows, cols, workers, fetchers, depth) in [(8u8, 8u8, [8u32, 8u32], 32u32, 16u32), (4, 4, [16, 8], 32, 16), (8, 8, [8, 4], 32, 32), (8, 4, [16, 8], 64, 16)] {
        for queue in [None, Some(0x1000_0000u64)] {
            let cfg = Config { tile: Tile { rows, cols }, workers, fetchers, depth, queue, wide: false };
            let built = lightmm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{rows}x{cols} {workers:?} {fetchers} {depth}: {e}"));
            assert!(built.words.len() * 4 <= 0x4000, "{} bytes", built.words.len() * 4);
            assert!(lightmm::block_threads(&cfg) <= 1024);
            assert!(built.shared_bytes <= 48 * 1024, "{} bytes of shared memory", built.shared_bytes);
        }
    }
}

// WIDE: A transposed in shared memory and 128-bit shared loads. Every element against the
// processor, for the shapes the card will run in small, and the card's shapes build and fit.
#[test]
fn the_wide_kernel() {
    for (m, k, n, rows, cols, workers, fetchers, depth) in [
        (16u32, 16u32, 16u32, 4u8, 4u8, [2u32, 2u32], 2u32, 8u32),
        (32, 32, 32, 8, 8, [2, 2], 4, 16),
        (32, 16, 32, 8, 4, [4, 2], 4, 8),
        (64, 32, 32, 4, 4, [4, 4], 8, 16),
        (16, 32, 64, 8, 8, [4, 1], 8, 8),
    ] {
        let mx = Matrices { a: A, b: B, c: C, m, k, n };
        let cfg = Config { tile: Tile { rows, cols }, workers, fetchers, depth, queue: None, wide: true };
        let stats = run(&mx, &cfg, 1, &format!("wide {rows}x{cols} {workers:?} f{fetchers} d{depth}"));
        // A worker's step makes rows / 4 + cols / 4 shared loads.
        let steps = m as u64 * n as u64 / (rows as u64 * cols as u64) * k as u64;
        assert_eq!(stats.shared_loads, steps * (rows as u64 / 4 + cols as u64 / 4), "{rows}x{cols}");
        assert_eq!(lightmm::worker_step_instructions(&cfg), rows as u32 / 4 + cols as u32 / 4 + rows as u32 * cols as u32 + 5);
        // The same product by the kernel that is not wide gives the same bits (checked against the processor inside `run`).
        run(&mx, &Config { wide: false, ..cfg }, 1, "not wide");
    }
    assert!(lightmm::build(&Matrices { a: A, b: B, c: C, m: 16, k: 16, n: 16 }, &Config { tile: Tile { rows: 2, cols: 4 }, workers: [2, 2], fetchers: 2, depth: 8, queue: None, wide: true }).is_err());
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for (rows, cols, workers, fetchers, depth) in [(8u8, 8u8, [16u32, 16u32], 32u32, 16u32), (8, 8, [16, 16], 64, 16), (8, 8, [16, 16], 32, 8), (8, 8, [8, 16], 32, 16), (8, 8, [8, 16], 32, 8), (8, 4, [16, 16], 32, 16), (4, 4, [16, 16], 32, 16), (8, 8, [16, 8], 32, 16)] {
        let cfg = Config { tile: Tile { rows, cols }, workers, fetchers, depth, queue: None, wide: true };
        let built = lightmm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{rows}x{cols} {workers:?} {fetchers} {depth}: {e}"));
        assert!(built.words.len() * 4 <= 0x4000, "{} bytes", built.words.len() * 4);
        assert!(lightmm::block_threads(&cfg) <= 1024);
        assert!(built.shared_bytes <= 48 * 1024, "{rows}x{cols} {workers:?} d{depth}: {} bytes of shared memory", built.shared_bytes);
        lightmm::grid(&mx, &cfg, 1).unwrap();
    }
}
