// The Sniper Gun in the interpreter: every element of C against the processor, for 2 and 3
// stages, with and without padding, every tile, depths 8 and 16, groups 4 and 8, tile counts 2 to
// 5 (both ends of the loop that is unrolled by 2); twice, the same bits; stages 2 without padding
// gives champmm's bits; the autotune list builds for the card.
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sim::{self, Sparse};
use vi0_arch::snipermm::{self, Config};
use vi0_arch::tilemm::Tile;
use vi0_arch::{champmm, fpmatmul};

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

fn run(mx: &Matrices, words: &[u32], grid: [u32; 3], block: [u32; 3], shared: u32) -> Vec<u32> {
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
    mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
    mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0xDEAD_BEEF));
    mem.rule(0x6000_0000, 1 << 20, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(words).unwrap(), grid, block, shared, &mut mem, &fma, 2_000_000_000).unwrap();
    (0..mx.m as u64 * mx.n as u64).map(|i| mem.word(mx.c + 4 * i).unwrap()).collect()
}

#[test]
fn every_element_is_the_processor_s() {
    let mut cases = 0;
    let mut refused = 0;
    for (rows, cols, threads) in [(4u8, 4u8, [8u32, 8u32]), (8, 4, [8, 8]), (4, 8, [8, 8]), (8, 8, [8, 8])] {
        for depth in [8u32, 16] {
            for group in [4u32, 8] {
                if depth % group != 0 {
                    continue;
                }
                for stages in [2u32, 3] {
                    for pad in [0u32, 4] {
                        for tiles in [2u32, 3, 4, 5] {
                            let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
                            let mx = Matrices { a: A, b: B, c: C, m: br, k: depth * tiles, n: 2 * bc };
                            let cfg = Config { tile: Tile { rows, cols }, threads, depth, group, stages, pad, timed: None, split: false, interleave: false };
                            let built = match snipermm::build(&mx, &cfg) {
                                Ok(b) => b,
                                // Too many registers for so small a block (its chunks a thread grow): refused, not wrong.
                                Err(vi0_arch::champmm::Error::Registers { .. }) => {
                                    refused += 1;
                                    continue;
                                }
                                Err(e) => panic!("{cfg:?} {mx:?}: {e}"),
                            };
                            let (g, b) = snipermm::grid(&mx, &cfg).unwrap();
                            let c1 = run(&mx, &built.words, g, b, built.shared_bytes);
                            for row in 0..mx.m {
                                for col in 0..mx.n {
                                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                                    assert_eq!(c1[(row * mx.n + col) as usize], want, "{cfg:?} k {}: C[{row}][{col}]", mx.k);
                                }
                            }
                            let c2 = run(&mx, &built.words, g, b, built.shared_bytes);
                            assert_eq!(c1, c2, "{cfg:?}: not the same bits twice");
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases >= 120, "{cases} cases ({refused} refused for registers)");
}

#[test]
fn two_stages_without_padding_is_champmm() {
    for (rows, cols, threads, depth, group) in [(4u8, 4u8, [8u32, 8u32], 8u32, 8u32), (8, 8, [8, 8], 16, 4), (8, 4, [8, 8], 8, 4)] {
        let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
        let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 3 * depth, n: bc };
        let s = snipermm::build(&mx, &Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 0, timed: None, split: false, interleave: false }).unwrap();
        let c = champmm::build(&mx, &champmm::Config { tile: Tile { rows, cols }, threads, depth, group, timed: None, tickets: None }).unwrap();
        let (g, b) = snipermm::grid(&mx, &Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 0, timed: None, split: false, interleave: false }).unwrap();
        assert_eq!(run(&mx, &s.words, g, b, s.shared_bytes), run(&mx, &c.words, g, b, c.shared_bytes));
    }
}

#[test]
fn the_timing_stores_seven_sums() {
    let mx = Matrices { a: A, b: B, c: C, m: 64, k: 48, n: 64 };
    let cfg = Config { tile: Tile { rows: 4, cols: 4 }, threads: [8, 8], depth: 16, group: 8, stages: 3, pad: 4, timed: Some(0x6000_0000), split: false, interleave: false };
    let built = snipermm::build(&mx, &cfg).unwrap();
    let (g, b) = snipermm::grid(&mx, &cfg).unwrap();
    let mut mem = Sparse::new();
    mem.rule(A, 4 * 64 * 48, Box::new(|i| av(i).to_bits()));
    mem.rule(B, 4 * 48 * 64, Box::new(|i| bv(i).to_bits()));
    mem.rule(C, 4 * 64 * 64, Box::new(|_| 0xDEAD_BEEF));
    mem.rule(0x6000_0000, 4 * 7 * 4, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), g, b, built.shared_bytes, &mut mem, &fma, 100_000_000).unwrap();
    for block in 0..(g[0] as u64) {
        for s in 0..7u64 {
            let v = mem.word(0x6000_0000 + 4 * (7 * block + s)).unwrap();
            assert!(v != 0xDEAD_BEEF, "block {block} stage {s}");
        }
    }
}

#[test]
fn the_autotune_list_builds_for_the_card() {
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    let list = snipermm::settings();
    assert!(!list.is_empty() && list.len() <= 16, "{} settings", list.len());
    for cfg in list {
        let built = snipermm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        assert!(built.words.len() * 4 <= 0x4000, "{cfg:?}: {} bytes", built.words.len() * 4);
        assert!(built.registers <= 253 && built.shared_bytes <= 48 * 1024, "{cfg:?}: {} registers, {} bytes", built.registers, built.shared_bytes);
        let timed = Config { timed: Some(0x1000_0000), ..cfg };
        let built = snipermm::build(&mx, &timed).unwrap_or_else(|e| panic!("timed {cfg:?}: {e}"));
        assert!(built.words.len() * 4 <= 0x4000 && built.registers <= 253, "timed {cfg:?}");
    }
}

// What `vi0os card boot --sniper --scout` launches at 8192 builds and fits a 16 KiB code slot:
// the champion with and without timing, champmm's run-48 setting with and without timing.
#[test]
fn the_scout_s_kernels_build_for_the_card() {
    use vi0_arch::fmaloop;
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for timed in [None, Some(bags + (128 << 20) + (64 << 20))] {
        let s = fmaloop::Shape { out: mx.c, grid: [512, 512], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 1024, mul: 1.0, add: 1.0, tickets: None, timed };
        assert!(fmaloop::build(&s).unwrap().words.len() * 4 <= 0x4000);
        let cfg = champmm::Config { tile: Tile { rows: 4, cols: 4 }, threads: [16, 16], depth: 16, group: 8, timed, tickets: None };
        let b = champmm::build(&mx, &cfg).unwrap();
        assert!(b.words.len() * 4 <= 0x4000 && b.registers <= 253);
    }
}

// SPLIT COLUMNS: every element the processor's and the same bits as without, for both stage
// counts, pads and tile counts.
#[test]
fn split_columns_give_the_same_elements() {
    let mut cases = 0;
    for (rows, threads, depth, group) in [(8u8, [8u32, 8u32], 8u32, 4u32), (8, [8, 8], 16, 8), (4, [8, 8], 16, 8), (8, [4, 8], 8, 8)] {
        for stages in [2u32, 3] {
            for pad in [0u32, 4] {
                for tiles in [2u32, 3, 5] {
                    let (br, bc) = (threads[1] * rows as u32, threads[0] * 8);
                    let mx = Matrices { a: A, b: B, c: C, m: br, k: depth * tiles, n: 2 * bc };
                    let base = Config { tile: Tile { rows, cols: 8 }, threads, depth, group, stages, pad, timed: None, split: false, interleave: false };
                    let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &Config { split: true, ..base })) {
                        (Ok(a), Ok(b)) => (a, b),
                        (Err(vi0_arch::champmm::Error::Registers { .. }), _) => continue,
                        (x, y) => panic!("{base:?}: {:?} {:?}", x.err(), y.err()),
                    };
                    let (g, bl) = snipermm::grid(&mx, &base).unwrap();
                    let c_split = run(&mx, &b.words, g, bl, b.shared_bytes);
                    for row in 0..mx.m {
                        for col in 0..mx.n {
                            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                            assert_eq!(c_split[(row * mx.n + col) as usize], want, "split {base:?}: C[{row}][{col}]");
                        }
                    }
                    assert_eq!(c_split, run(&mx, &a.words, g, bl, a.shared_bytes), "{base:?}");
                    cases += 1;
                }
            }
        }
    }
    assert!(cases >= 20, "{cases} cases");
}

// INTERLEAVED LOADS: every element the processor's and the same bits as without, alone and with
// split columns, for both stage counts and tile counts.
#[test]
fn interleaved_loads_give_the_same_elements() {
    let mut cases = 0;
    for (rows, cols, threads, depth, group) in [(8u8, 8u8, [8u32, 8u32], 16u32, 8u32), (8, 8, [8, 8], 8, 4), (4, 4, [8, 8], 16, 8), (8, 4, [8, 8], 8, 8)] {
        for stages in [2u32, 3] {
            for split in [false, true] {
                for tiles in [2u32, 3] {
                    let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
                    let mx = Matrices { a: A, b: B, c: C, m: br, k: depth * tiles, n: 2 * bc };
                    let base = Config { tile: Tile { rows, cols }, threads, depth, group, stages, pad: 4, timed: None, split, interleave: false };
                    let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &Config { interleave: true, ..base })) {
                        (Ok(a), Ok(b)) => (a, b),
                        (Err(vi0_arch::champmm::Error::Registers { .. }), _) => continue,
                        (x, y) => panic!("{base:?}: {:?} {:?}", x.err(), y.err()),
                    };
                    let (g, bl) = snipermm::grid(&mx, &base).unwrap();
                    let c_new = run(&mx, &b.words, g, bl, b.shared_bytes);
                    for row in 0..mx.m {
                        for col in 0..mx.n {
                            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                            assert_eq!(c_new[(row * mx.n + col) as usize], want, "interleaved {base:?}: C[{row}][{col}]");
                        }
                    }
                    assert_eq!(c_new, run(&mx, &a.words, g, bl, a.shared_bytes), "{base:?}");
                    cases += 1;
                }
            }
        }
    }
    assert!(cases >= 20, "{cases} cases");
    // The card's setting builds and fits, timed too.
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for (split, interleave, timed) in [(false, false, None), (true, false, None), (true, true, None), (true, true, Some(0x1000_0000u64))] {
        let cfg = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed, split, interleave };
        let b = snipermm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        assert!(b.words.len() * 4 <= 0x4000 && b.registers <= 253, "{cfg:?}");
    }
}
