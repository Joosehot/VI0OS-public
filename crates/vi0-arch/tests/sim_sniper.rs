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
                            let cfg = Config { tile: Tile { rows, cols }, threads, depth, group, stages, pad, timed: None, split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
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
        let s = snipermm::build(&mx, &Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 0, timed: None, split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None }).unwrap();
        let c = champmm::build(&mx, &champmm::Config { tile: Tile { rows, cols }, threads, depth, group, timed: None, tickets: None }).unwrap();
        let (g, b) = snipermm::grid(&mx, &Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 0, timed: None, split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None }).unwrap();
        assert_eq!(run(&mx, &s.words, g, b, s.shared_bytes), run(&mx, &c.words, g, b, c.shared_bytes));
    }
}

#[test]
fn the_timing_stores_seven_sums() {
    let mx = Matrices { a: A, b: B, c: C, m: 64, k: 48, n: 64 };
    let cfg = Config { tile: Tile { rows: 4, cols: 4 }, threads: [8, 8], depth: 16, group: 8, stages: 3, pad: 4, timed: Some(0x6000_0000), split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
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
        let s = fmaloop::Shape { out: mx.c, grid: [512, 512], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 1024, mul: 1.0, add: 1.0, tickets: None, timed, trace: None };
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
                    let base = Config { tile: Tile { rows, cols: 8 }, threads, depth, group, stages, pad, timed: None, split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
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
                    let base = Config { tile: Tile { rows, cols }, threads, depth, group, stages, pad: 4, timed: None, split, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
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
        let cfg = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed, split, interleave, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
        let b = snipermm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        assert!(b.words.len() * 4 <= 0x4000 && b.registers <= 253, "{cfg:?}");
    }
}

// THE THREE FIXES (banks, reuse, pinned scoreboards): every element the processor's, the same bits
// as without; and, because the interpreter does not look at scheduling words, a static check of
// them: every multiply-add's a and b come from a shared load whose scoreboard is waited on between
// that load and the multiply-add.
fn ffma_srcs(c: &[u32; 4]) -> (u32, u32, u32) {
    (c[0] >> 24 & 0xFF, c[1] & 0xFF, c[2] & 0xFF)
}

fn check_waits(words: &[u32], what: &str) -> (usize, usize, usize, usize) {
    use vi0_arch::{sm70sched, sm70timed};
    let code: Vec<[u32; 4]> = words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
    let t = sm70timed::targets(&code).unwrap();
    let mut best = (0usize, 0usize, 0usize);
    for (i, tg) in t.iter().enumerate() {
        if let Some(top) = *tg {
            if top <= i {
                let f = code[top..=i].iter().filter(|c| c[0] & 0xFFF == 0x223).count();
                if f > best.2 {
                    best = (top, i, f);
                }
            }
        }
    }
    let (top, bra, _) = best;
    // The group loop's body, twice over (a load of the first lap feeds nothing of the second).
    let body = &code[top..=bra];
    let (mut same_bank, mut reuse, mut lds_waiting) = (0, 0, 0);
    for (j, c) in body.iter().enumerate() {
        let d = sm70sched::read(c[3]);
        if c[0] & 0xFFF == 0x984 && d.wait_mask != 0 {
            lds_waiting += 1;
        }
        if c[0] & 0xFFF != 0x223 {
            continue;
        }
        let (a, b, acc) = ffma_srcs(c);
        if a % 2 == b % 2 && b % 2 == acc % 2 {
            same_bank += 1;
        }
        if d.reuse_mask != 0 {
            reuse += 1;
        }
        for r in [a, b] {
            // The last shared load before this multiply-add (in the body) that writes r.
            let writer = (0..j).rev().find(|&q| {
                let w = &body[q];
                w[0] & 0xFFF == 0x984 && {
                    let dst = w[0] >> 16 & 0xFF;
                    let n = match w[2] >> 9 & 7 { 5 => 2, 6 => 4, _ => 1 };
                    r >= dst && r < dst + n
                }
            });
            if let Some(q) = writer {
                let bar = sm70sched::read(body[q][3]).wr_bar.unwrap_or_else(|| panic!("{what}: the load at {q} sets no scoreboard"));
                let waited = (q + 1..=j).any(|z| sm70sched::read(body[z][3]).wait_mask >> bar & 1 == 1);
                assert!(waited, "{what}: the multiply-add at {} reads R{r}, loaded at {} on scoreboard {bar}, and nothing between waits for it", top + j, top + q);
            }
        }
    }
    (body.len(), same_bank, reuse, lds_waiting)
}

#[test]
fn the_three_fixes() {
    // Elements, small shapes.
    let mut cases = 0;
    for (rows, cols, threads, depth, group) in [(8u8, 8u8, [8u32, 8u32], 16u32, 8u32), (8, 8, [8, 8], 8, 4), (4, 4, [8, 8], 16, 8)] {
        for (banks, reuse, pin) in [(true, false, false), (true, true, false), (true, true, true), (false, false, true)] {
            for tiles in [2u32, 3] {
                let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
                let mx = Matrices { a: A, b: B, c: C, m: br, k: depth * tiles, n: 2 * bc };
                let base = Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 4, timed: None, split: cols == 8, interleave: true, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                let fixed = Config { banks, reuse, pin, ..base };
                let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &fixed)) {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(vi0_arch::champmm::Error::Registers { .. }), _) => continue,
                    (x, y) => panic!("{fixed:?}: {:?} {:?}", x.err(), y.err()),
                };
                let (g, bl) = snipermm::grid(&mx, &base).unwrap();
                let c_new = run(&mx, &b.words, g, bl, b.shared_bytes);
                for row in 0..mx.m {
                    for col in 0..mx.n {
                        let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                        assert_eq!(c_new[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                    }
                }
                assert_eq!(c_new, run(&mx, &a.words, g, bl, a.shared_bytes), "{fixed:?}");
                check_waits(&b.words, &format!("{fixed:?}"));
                cases += 1;
            }
        }
    }
    assert!(cases >= 12, "{cases}");
    // The card's setting: the table, step by step, and the waits checked.
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    let base = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    for (what, cfg) in [("run 54", base), ("+banks", Config { banks: true, ..base }), ("+banks +reuse", Config { banks: true, reuse: true, ..base }), ("+banks +reuse +pin", Config { banks: true, reuse: true, pin: true, ..base }), ("+all, timed", Config { banks: true, reuse: true, pin: true, timed: Some(0x1000_0000), ..base })] {
        let built = snipermm::build(&mx, &cfg).unwrap();
        assert!(built.words.len() * 4 <= 0x4000 && built.registers <= 253);
        let (len, same, reuse, waiting) = check_waits(&built.words, what);
        println!("TABLE {what}: body {len} instructions, FFMA all 3 sources in one bank (mod 2) {same} / 512, FFMA with reuse {reuse} / 512, LDS waiting {waiting} / 32");
        if cfg.banks {
            assert_eq!(same, 0, "{what}");
        }
        if cfg.reuse {
            assert!(reuse >= 400, "{what}: {reuse}");
        }
        if cfg.pin {
            assert_eq!(waiting, 0, "{what}");
        }
    }
}

// With pinned scoreboards the tile's global loads share scoreboard 5: every shared store that
// writes a chunk register into shared memory must wait for the global load that filled it.
#[test]
fn pinned_global_loads_are_waited_for_before_their_stores() {
    use vi0_arch::sm70sched;
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    for stages in [2u32, 3] {
        for timed in [None, Some(0x1000_0000u64)] {
            let cfg = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages, pad: 4, timed, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
            let built = match snipermm::build(&mx, &cfg) { Ok(b) => b, Err(vi0_arch::champmm::Error::Registers { .. }) => continue, Err(e) => panic!("{e}") };
            let code: Vec<[u32; 4]> = built.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
            let mut checked = 0;
            for (j, c) in code.iter().enumerate() {
                if c[0] & 0xFFF != 0x988 {
                    continue;
                }
                let data = c[1] & 0xFF;
                // The last global load before this store that wrote its data register.
                if let Some(q) = (0..j).rev().find(|&q| code[q][0] & 0xFFF == 0x981 && { let dst = code[q][0] >> 16 & 0xFF; let n = match code[q][2] >> 9 & 7 { 5 => 2, 6 => 4, _ => 1 }; data >= dst && data < dst + n }) {
                    let bar = sm70sched::read(code[q][3]).wr_bar.expect("a global load without a scoreboard");
                    assert!((q + 1..=j).any(|z| sm70sched::read(code[z][3]).wait_mask >> bar & 1 == 1), "stages {stages}: the store at {j} of R{data} (loaded at {q}, scoreboard {bar}) waits for nothing");
                    checked += 1;
                }
            }
            assert!(checked > 0, "stages {stages}");
        }
    }
}

// CONFLICTS of the card's setting (run 54's kernel and the three fixes), counted from one block run
// in the interpreter, for docs/SNIPER_RUN55.md.
// Shared memory: 32 banks of 4 bytes; an access of n words a lane is served in phases of 32 / n
// lanes (32, 16 or 8); a phase needs as many wavefronts as the most distinct words any one bank
// holds in it; the least is n. (NVIDIA's documented model; the 8-lane phases of 128-bit accesses
// are widely reported, not measured on this card.)
// Registers: the bank is the register's number mod 2 (published for Volta, not measured here); a
// multiply-add's source read from the reuse cache does not touch a bank.
#[test]
fn conflicts_of_the_card_s_setting() {
    use std::collections::BTreeMap;
    let mx = Matrices { a: A, b: B, c: C, m: 128, k: 16 * 3, n: 64 };
    let base = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    for (what, cfg) in [("run 54", base), ("+banks", Config { banks: true, ..base }), ("+banks +reuse", Config { banks: true, reuse: true, ..base }), ("+banks +reuse +pin", Config { banks: true, reuse: true, pin: true, ..base }), ("CCommander (+free loads +stay +B as STS.128)", Config { banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, ..base }), ("CCommander (+A shifted)", Config { banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, shift_a: true, ..base }), ("CCommander (+ports +stay everywhere)", Config { banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, shift_a: true, ports: true, stay_all: true, ..base })] {
        let built = snipermm::build(&mx, &cfg).unwrap();
        let code = sm70sim::words_to_code(&built.words).unwrap();
        let (g, bl) = snipermm::grid(&mx, &cfg).unwrap();
        assert_eq!(g[0] * g[1], 1, "one block");
        let mut mem = Sparse::new();
        mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
        mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
        mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0));
        let (_, trace) = sm70sim::run_block_traced(&code, g, bl, [0, 0, 0], built.shared_bytes, &mut mem, &fma, 2_000_000_000).unwrap();
        // (pc, k-th time this thread ran it, warp) -> the lanes' (byte, words).
        let mut seen: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut warp_acc: BTreeMap<(u32, u32, u32), Vec<(u32, u8, bool)>> = BTreeMap::new();
        for x in &trace {
            let k = seen.entry((x.pc, x.thread)).or_insert(0);
            warp_acc.entry((x.pc, *k, x.thread / 32)).or_default().push((x.byte, x.words, x.store));
            *k += 1;
        }
        // By kind: (load or store, words) -> (warp accesses, wavefronts, least wavefronts, pcs)
        let mut kinds: BTreeMap<(bool, u8), (u64, u64, u64, std::collections::BTreeSet<u32>)> = BTreeMap::new();
        let mut per_pc: BTreeMap<u32, (bool, u8, u64, u64)> = BTreeMap::new();
        for ((pc, _, _), lanes) in &warp_acc {
            let (_, n, store) = lanes[0];
            let phase = 32 / n as usize;
            let mut waves = 0u64;
            for ph in lanes.chunks(phase) {
                let mut banks: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
                for &(byte, words, _) in ph {
                    for w in 0..words as u32 {
                        let word = byte / 4 + w;
                        banks.entry(word % 32).or_default().insert(word);
                    }
                }
                waves += banks.values().map(|s| s.len() as u64).max().unwrap_or(0);
            }
            // The least: one wavefront a phase.
            let least = (lanes.len() as u64).div_ceil(phase as u64);
            let e = kinds.entry((store, n)).or_insert((0, 0, 0, Default::default()));
            e.0 += 1;
            e.1 += waves;
            e.2 += least;
            e.3.insert(*pc);
            let q = per_pc.entry(*pc).or_insert((store, n, 0, 0));
            q.2 += waves;
            q.3 += least;
        }
        for ((store, n), (count, waves, least, pcs)) in &kinds {
            println!("CONFLICTS {what}: shared {} of {} bits: {} instructions, {count} warp accesses, {waves} wavefronts for the least {least} ({:.2} x)", if *store { "stores" } else { "loads" }, 32 * *n as u32, pcs.len(), *waves as f64 / *least as f64);
            if cfg.shift_a || (cfg.stores && (!*store || *n == 4)) {
                assert_eq!(waves, least, "{what}: shared {} of {} bits conflict", if *store { "stores" } else { "loads" }, 32 * *n as u32);
            }
        }
        let worst: Vec<String> = per_pc.iter().filter(|(_, v)| v.2 > v.3).map(|(pc, v)| format!("{pc} ({} {} bits, {:.2} x)", if v.0 { "STS" } else { "LDS" }, 32 * v.1 as u32, v.2 as f64 / v.3 as f64)).collect();
        // Which array each store writes: A's area of a stage comes first (depth x (rows of the block + pad) words).
        let a_bytes = 4 * cfg.depth * (cfg.threads[1] * cfg.tile.rows as u32 + cfg.pad);
        let mut by_array: BTreeMap<(String, String), u32> = BTreeMap::new();
        for x in trace.iter().filter(|x| x.store && x.thread == 0) {
            let q = per_pc[&x.pc];
            let stage_bytes = a_bytes + 4 * cfg.depth * (cfg.threads[0] * cfg.tile.cols as u32 + cfg.pad);
            let array = if x.byte % stage_bytes.max(1) < a_bytes { "A" } else { "B" };
            by_array.entry((array.to_string(), format!("{:.2}", q.2 as f64 / q.3 as f64))).or_insert(0);
            *by_array.get_mut(&(array.to_string(), format!("{:.2}", q.2 as f64 / q.3 as f64))).unwrap() += 1;
        }
        println!("CONFLICTS {what}: thread 0's shared stores by array and factor (shared {} bytes, {} stages, A's area {a_bytes} bytes a stage): {}", built.shared_bytes, cfg.stages, by_array.iter().map(|((a, f), c)| format!("{a} {c} at {f} x")).collect::<Vec<_>>().join(", "));
        let mut hist: BTreeMap<(bool, String), u32> = BTreeMap::new();
        for v in per_pc.values() {
            *hist.entry((v.0, format!("{:.2}", v.2 as f64 / v.3 as f64))).or_insert(0) += 1;
        }
        println!("CONFLICTS {what}: instructions with more wavefronts than the least: {} of {}; by factor: {}", worst.len(), per_pc.len(), hist.iter().map(|((st, f), c)| format!("{c} {} at {f} x", if *st { "STS" } else { "LDS" })).collect::<Vec<_>>().join(", "));
        println!("CONFLICTS {what}: the first such: {}", worst.iter().take(4).cloned().collect::<Vec<_>>().join(", "));
        // Register banks of the group loop's multiply-adds.
        let t = vi0_arch::sm70timed::targets(&code).unwrap();
        let (mut top, mut bra, mut most) = (0, 0, 0);
        for (i, tg) in t.iter().enumerate() {
            if let Some(tp) = *tg {
                if tp <= i {
                    let f = code[tp..=i].iter().filter(|c| c[0] & 0xFFF == 0x223).count();
                    if f > most {
                        (top, bra, most) = (tp, i, f);
                    }
                }
            }
        }
        let (mut three, mut two) = (0, 0);
        let (mut reused_prev, mut reused_b) = (false, false);
        let (mut no_stay, mut body) = (0, 0);
        for c in &code[top..=bra] {
            body += 1;
            let dd = vi0_arch::sm70sched::read(c[3]);
            let variable = matches!(c[0] & 0xFFF, 0x984 | 0x981 | 0x988 | 0xB1D);
            if !dd.yld {
                no_stay += 1;
            }
            // As ptxas: no bit 109 on a fixed-latency instruction with a delay of 3 or more.
            if cfg.stay_all {
                assert!(!(dd.yld && dd.delay > 2 && !variable), "{what}: bit 109 on a fixed-latency instruction with delay {}", dd.delay);
                assert!(dd.yld || (dd.delay > 2 && !variable), "{what}: no bit 109 on an instruction with delay {}", dd.delay);
            }
            if c[0] & 0xFFF != 0x223 {
                reused_prev = false;
                reused_b = false;
                continue;
            }
            let (a, b, acc) = ffma_srcs(c);
            if a % 2 == b % 2 && b % 2 == acc % 2 {
                three += 1;
            }
            // The sources that are read from a bank: a not, if the previous multiply-add set reuse for it.
            let mut banked: Vec<u32> = vec![acc];
            if !reused_prev {
                banked.push(a);
            }
            if !reused_b {
                banked.push(b);
            }
            if banked.iter().filter(|&&r| r % 2 == 0).count() >= 2 || banked.iter().filter(|&&r| r % 2 == 1).count() >= 2 {
                two += 1;
            }
            reused_prev = reuse_a(c);
            reused_b = vi0_arch::sm70sched::read(c[3]).reuse_mask & 2 == 2;
        }
        if cfg.ports {
            assert_eq!(two, 8, "{what}: multiply-adds reading two sources from one bank");
        }
        println!("CONFLICTS {what}: group loop instructions without bit 109: {no_stay} of {body}");
        println!("CONFLICTS {what}: register banks (mod 2) in the group loop's {most} multiply-adds: all three sources in one bank {three}; two or more of the sources read from the banks in one bank {two}");
    }
}

fn reuse_a(c: &[u32; 4]) -> bool {
    vi0_arch::sm70sched::read(c[3]).reuse_mask & 1 == 1
}

// SMALL LOOP BODIES: the group loop with 1, 2 or 4 steps (64, 128 or 256 multiply-adds) instead
// of 8, all three fixes kept, the registers held at the 8-step kernel's count (same occupancy):
// every element the processor's, the scheduling words checked statically, and the loop's length.
#[test]
fn small_loop_bodies() {
    for (rows, cols, threads, depth) in [(8u8, 8u8, [8u32, 8u32], 16u32), (8, 8, [8, 16], 16), (4, 4, [8, 8], 16), (8, 8, [8, 8], 8)] {
        for group in [1u32, 2, 4] {
            if depth % group != 0 {
                continue;
            }
            for tiles in [2u32, 3] {
                let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
                let mx = Matrices { a: A, b: B, c: C, m: br, k: depth * tiles, n: 2 * bc };
                let cfg = Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 4, timed: None, split: cols == 8, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                let built = snipermm::build(&mx, &cfg).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
                let (g, bl) = snipermm::grid(&mx, &cfg).unwrap();
                let c_new = run(&mx, &built.words, g, bl, built.shared_bytes);
                for row in 0..mx.m {
                    for col in 0..mx.n {
                        let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                        assert_eq!(c_new[(row * mx.n + col) as usize], want, "{cfg:?}: C[{row}][{col}]");
                    }
                }
                check_waits(&built.words, &format!("{cfg:?}"));
            }
        }
    }
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    let base = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    let floor = snipermm::build(&mx, &base).unwrap().registers;
    for group in [8u32, 4, 2, 1] {
        let cfg = Config { group, registers_floor: floor, ..base };
        let built = snipermm::build(&mx, &cfg).unwrap();
        let natural = snipermm::build(&mx, &Config { registers_floor: 0, ..cfg }).unwrap().registers;
        assert!(built.words.len() * 4 <= 0x4000 && built.registers <= 253);
        let (len, same, reuse, waiting) = check_waits(&built.words, &format!("group {group}"));
        let ffma = 64 * group;
        println!("BODY group {group}: loop {len} instructions ({ffma} FFMA + {} other), {} laps a tile; kernel {} instructions ({} bytes); registers {} (the kernel names {natural}); same-bank FFMA {same} / {ffma}, reuse {reuse} / {ffma}, LDS waiting {waiting} / {}", len - ffma as usize, 16 / group, built.words.len() / 4, built.words.len() * 4, built.registers, 4 * group);
    }
}

// THE TILE-LOOP TRACE: the traced kernel's C is the untraced kernel's, bit for bit; every
// instruction outside the trace's places is the untraced kernel's, scheduling word included
// (the trace is put in after scheduling); the sampled warps store tiles * words_a_tile readings.
#[test]
fn the_tile_loop_trace() {
    use vi0_arch::snipermm::{trace_layout, TRACE_STRIDE};
    let t_at = 0x7000_0000u64;
    for (rows, cols, threads, depth, group) in [(8u8, 8u8, [8u32, 16u32], 16u32, 8u32), (8, 8, [8, 8], 16, 4), (4, 4, [8, 8], 8, 8)] {
        for tiles in [2u32, 3] {
            let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: depth * tiles, n: bc };
            let base = Config { tile: Tile { rows, cols }, threads, depth, group, stages: 2, pad: 4, timed: None, split: cols == 8, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
            let traced = Config { trace: Some(t_at), ..base };
            let (a, b) = (snipermm::build(&mx, &base).unwrap(), snipermm::build(&mx, &traced).unwrap());
            let (g, bl) = snipermm::grid(&mx, &base).unwrap();
            assert_eq!(run(&mx, &b.words, g, bl, b.shared_bytes), run(&mx, &a.words, g, bl, a.shared_bytes), "{traced:?}");
            for row in [0, mx.m - 1] {
                let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, 3, 1, &fma).to_bits();
                assert_eq!(run(&mx, &b.words, g, bl, b.shared_bytes)[(row * mx.n + 3) as usize], want);
            }
            // Outside the trace, the same instructions in the same order.
            let ca: Vec<&[u32]> = a.words.chunks(4).collect();
            let cb: Vec<&[u32]> = b.words.chunks(4).collect();
            let is_trace = |c: &[u32]| (c[0] & 0xFFF == 0x805) || (c[0] & 0xFFF == 0x986 && c[0] >> 12 & 0xF == 3);
            // The trace's own: readings and stores, the NOP between them, the pointer steps (they write the trace pointer).
            let (_, _, _, wpt, _) = trace_layout(&mx, &traced).unwrap();
            // The trace pointer: the address register of the trace's stores.
            let t_ptr = cb.iter().find(|c| is_trace(c) && c[0] & 0xFFF == 0x986).map(|c| c[0] >> 24 & 0xFF).unwrap();
            let mut rest: Vec<&[u32]> = Vec::new();
            let mut j = 0;
            let mut readings = 0;
            while j < cb.len() {
                if cb[j][0] & 0xFFF == 0x805 {
                    assert!(cb[j + 1][0] & 0xFFF == 0x918 && is_trace(cb[j + 2]), "a reading at {j} is not followed by a NOP and the store");
                    readings += 1;
                    j += 3;
                    continue;
                }
                if cb[j][0] & 0xFFF == 0x810 && (cb[j][0] >> 16 & 0xFF) == t_ptr && j > 30 {
                    j += 1;
                    continue;
                }
                rest.push(cb[j]);
                j += 1;
            }
            // The trace's setup at the start: 10 instructions more.
            assert_eq!(rest.len(), ca.len() + 10, "{traced:?}");
            // The same but for the delay (the scheduler spreads a latency over the placeholders after
            // it; the trace keeps at least that delay on each) and the branches' offsets (the code is longer).
            let strip = |c: &[u32]| -> [u32; 4] {
                let mut v = [c[0], c[1], c[2], c[3] & !(0xF << 9)];
                if c[0] & 0xFFF == 0x947 { v[1] = 0; }
                v
            };
            let same = rest[10..].iter().zip(&ca).filter(|(x, y)| strip(x) == strip(y)).count();
            assert_eq!(same, ca.len(), "{traced:?}: {} of {} instructions outside the trace differ beyond delays and branch offsets", ca.len() - same, ca.len());
            assert_eq!(readings as u32, 2 + 3 + 3, "readings in the code (a lap's three once)");
            // The readings in memory: sampled warps write words_a_tile * tiles words.
            let mut mem = Sparse::new();
            mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
            mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
            mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0));
            mem.rule(t_at, 1 << 20, Box::new(|_| 0xDEAD_BEEF));
            sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), g, bl, b.shared_bytes, &mut mem, &fma, 2_000_000_000).unwrap();
            let (blocks, warps, tl, wpt2, _) = trace_layout(&mx, &traced).unwrap();
            assert_eq!((tl, wpt2), (tiles, wpt));
            assert_eq!(blocks, g[0].div_ceil(TRACE_STRIDE));
            let n = (blocks * warps * tl * wpt) as u64;
            for w in 0..n {
                assert_ne!(mem.word(t_at + 4 * w), Some(0xDEAD_BEEF), "{traced:?}: trace word {w} of {n} not written");
            }
            assert_eq!(mem.word(t_at + 4 * n), Some(0xDEAD_BEEF), "{traced:?}: written past the end");
        }
    }
    // The card's setting: the cost in instructions a tile.
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    let base = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    let a = snipermm::build(&mx, &base).unwrap();
    let b = snipermm::build(&mx, &Config { trace: Some(0x1_0000_0000), ..base }).unwrap();
    let (blocks, warps, tiles, wpt, laps) = trace_layout(&mx, &Config { trace: Some(0x1_0000_0000), ..base }).unwrap();
    println!("TRACE card setting: kernel {} -> {} instructions; registers {} -> {}; a tile runs {} more instructions ({} readings of 3, {} pointer steps); {blocks} blocks x {warps} warps sampled, {tiles} tiles, {wpt} words a tile, {} bytes", a.words.len() / 4, b.words.len() / 4, a.registers, b.registers, 3 * wpt + laps + 1, wpt, laps + 1, 4 * blocks * warps * tiles * wpt);
}

// FIXES 4 AND 5: no global load of an ask waits on scoreboard 5 (the tile's other global loads),
// the groups' multiply-adds carry bit 109, and nothing else in the code changes; the elements are
// the processor's, and every global load still waits for the shared stores that read its
// registers before it writes them.
#[test]
fn the_two_waits_fixed() {
    use vi0_arch::sm70sched;
    for (rows, cols, threads, depth, group) in [(8u8, 8u8, [8u32, 8u32], 16u32, 8u32), (8, 8, [8, 8], 8, 4)] {
        for stages in [2u32, 3] {
            for tiles in [2u32, 3, 4] {
                let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
                let mx = Matrices { a: A, b: B, c: C, m: br, k: depth * tiles, n: 2 * bc };
                let cfg = Config { tile: Tile { rows, cols }, threads, depth, group, stages, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                let built = match snipermm::build(&mx, &cfg) { Ok(b) => b, Err(vi0_arch::champmm::Error::Registers { .. }) => continue, Err(e) => panic!("{e}") };
                let (g, bl) = snipermm::grid(&mx, &cfg).unwrap();
                let got = run(&mx, &built.words, g, bl, built.shared_bytes);
                for row in 0..mx.m {
                    for col in 0..mx.n {
                        let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                        assert_eq!(got[(row * mx.n + col) as usize], want, "{cfg:?}: C[{row}][{col}]");
                    }
                }
                check_waits(&built.words, &format!("{cfg:?}"));
            }
        }
    }
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    let before = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    let after = Config { free_ldg: true, stay: true, ..before };
    let (b0, b1) = (snipermm::build(&mx, &before).unwrap(), snipermm::build(&mx, &after).unwrap());
    assert_eq!(b0.words.len(), b1.words.len());
    assert_eq!(b0.registers, b1.registers);
    let c0: Vec<[u32; 4]> = b0.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
    let c1: Vec<[u32; 4]> = b1.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
    let (mut ldg_freed, mut ffma_stay, mut ldg_waiting_5) = (0, 0, 0);
    for (j, (p, q)) in c0.iter().zip(&c1).enumerate() {
        assert_eq!(p[..3], q[..3], "instruction {j}");
        let (d0, d1) = (sm70sched::read(p[3]), sm70sched::read(q[3]));
        if p[0] & 0xFFF == 0x981 {
            ldg_waiting_5 += (d1.wait_mask >> 5 & 1) as usize;
            if d0.wait_mask != d1.wait_mask {
                assert_eq!(d1.wait_mask, d0.wait_mask & !(1 << 5), "LDG {j}");
                ldg_freed += 1;
            }
            assert_eq!((d0.yld, d0.delay, d0.wr_bar, d0.rd_bar), (d1.yld, d1.delay, d1.wr_bar, d1.rd_bar));
        } else if p[0] & 0xFFF == 0x223 && d0.yld != d1.yld {
            assert!(d1.yld);
            assert_eq!(sm70sched::Deps { yld: true, ..d0 }, d1, "FFMA {j}");
            ffma_stay += 1;
        } else {
            assert_eq!(p[3], q[3], "instruction {j}");
        }
    }
    // Every global load: the shared stores before it (in the code, or around the tile loop) that
    // read a register it writes are waited for between them.
    let tile_top = (0..c1.len()).find(|&j| c1[j][0] & 0xFFF == 0x947 && sm70sched::read(c1[j][3]).wait_mask == 0x3F).unwrap();
    for (j, c) in c1.iter().enumerate() {
        if c[0] & 0xFFF != 0x981 {
            continue;
        }
        let dst = c[0] >> 16 & 0xFF;
        for q in (0..j).rev() {
            let s = &c1[q];
            if s[0] & 0xFFF == 0x988 && (dst..dst + 4).contains(&(s[1] & 0xFF)) {
                let bar = sm70sched::read(s[3]).rd_bar.expect("a store without a read barrier");
                assert!((q + 1..=j).any(|z| sm70sched::read(c1[z][3]).wait_mask >> bar & 1 == 1), "LDG {j} writes R{} read by STS {q} on scoreboard {bar}", s[1] & 0xFF);
                break;
            }
        }
    }
    println!("FIXED global loads no longer waiting on scoreboard 5: {ldg_freed}; still waiting: {ldg_waiting_5}; multiply-adds with bit 109: {ffma_stay}; tile-loop ask after instruction {tile_top}");
    assert!(ldg_freed >= 2 && ldg_waiting_5 == 0 && ffma_stay == 512, "{ldg_freed} {ldg_waiting_5} {ffma_stay}");
}

// FIX 6: the stores without bank conflicts give every element the processor's, for 2 and 3
// stages and several shapes, and the same C as the kernel without the fix.
#[test]
fn stores_without_conflicts() {
    let mut cases = 0;
    for (rows, cols, threads, depth, group) in [(8u8, 8u8, [8u32, 8u32], 16u32, 8u32), (8, 8, [8, 16], 16, 8), (4, 4, [8, 8], 16, 8), (8, 8, [8, 8], 16, 4)] {
        for stages in [2u32, 3] {
            for tiles in [2u32, 3] {
                let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
                let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: depth * tiles, n: bc };
                let base = Config { tile: Tile { rows, cols }, threads, depth, group, stages, pad: 4, timed: None, split: cols == 8, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                let fixed = Config { stores: true, ..base };
                let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &fixed)) {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(vi0_arch::champmm::Error::Registers { .. }), _) => continue,
                    (x, y) => panic!("{fixed:?}: {:?} {:?}", x.err(), y.err()),
                };
                let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
                let got = run(&mx, &b.words, g, bl, b.shared_bytes);
                for row in 0..mx.m {
                    for col in 0..mx.n {
                        let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                        assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                    }
                }
                assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes), "{fixed:?}");
                check_waits(&b.words, &format!("{fixed:?}"));
                cases += 1;
            }
        }
    }
    assert!(cases >= 8, "{cases}");
}

// FIX 7: the blocks in groups of G rows give every element the processor's (only which block
// computes which tile changes), for G = 2 and 4, and the same C as the blocks in rows.
#[test]
fn blocks_in_groups() {
    for (threads, raster, mb, nb) in [([8u32, 8u32], 2u32, 4u32, 2u32), ([8, 8], 4, 4, 4), ([8, 16], 2, 2, 2)] {
        let (br, bc) = (threads[1] * 8, threads[0] * 8);
        let mx = Matrices { a: A, b: B, c: C, m: mb * br, k: 32, n: nb * bc };
        let base = Config { tile: Tile { rows: 8, cols: 8 }, threads, depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
        let grouped = Config { raster, ..base };
        let (a, b) = (snipermm::build(&mx, &base).unwrap(), snipermm::build(&mx, &grouped).unwrap());
        let (g, bl) = snipermm::grid(&mx, &grouped).unwrap();
        let got = run(&mx, &b.words, g, bl, b.shared_bytes);
        for row in 0..mx.m {
            for col in 0..mx.n {
                let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                assert_eq!(got[(row * mx.n + col) as usize], want, "raster {raster}: C[{row}][{col}]");
            }
        }
        assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
        check_waits(&b.words, &format!("raster {raster}"));
    }
    // G must divide the rows of blocks.
    let mx = Matrices { a: A, b: B, c: C, m: 2 * 64, k: 32, n: 64 };
    let cfg = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 8], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 4, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    assert!(snipermm::build(&mx, &cfg).is_err());
}

// FIX 8: A's second half shifted 8 words gives every element the processor's, for 2 and 3
// stages, with and without the blocks in groups, and the same C as without it.
#[test]
fn a_shifted() {
    let mut cases = 0;
    for (threads, stages, raster) in [([8u32, 8u32], 2u32, 0u32), ([8, 16], 2, 2), ([8, 8], 3, 0), ([8, 16], 3, 2)] {
        for tiles in [2u32, 3] {
            let (br, bc) = (threads[1] * 8, threads[0] * 8);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 16 * tiles, n: 2 * bc };
            let base = Config { tile: Tile { rows: 8, cols: 8 }, threads, depth: 16, group: 8, stages, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
            let fixed = Config { shift_a: true, ..base };
            let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &fixed)) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(vi0_arch::champmm::Error::Registers { .. }), _) => continue,
                (x, y) => panic!("{fixed:?}: {:?} {:?}", x.err(), y.err()),
            };
            assert_eq!(b.shared_bytes, a.shared_bytes + 32 * stages);
            let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
            let got = run(&mx, &b.words, g, bl, b.shared_bytes);
            for row in 0..mx.m {
                for col in 0..mx.n {
                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                    assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                }
            }
            assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
            check_waits(&b.words, &format!("{fixed:?}"));
            cases += 1;
        }
    }
    assert!(cases >= 4, "{cases}");
}

// FIXES 9 AND 10: the swirl (and slot-1 reuse) and bit 109 everywhere in the groups give every
// element the processor's and the same C as without them.
#[test]
fn ports_and_stay_everywhere() {
    let mut cases = 0;
    for (threads, stages, group) in [([8u32, 8u32], 2u32, 8u32), ([8, 16], 2, 8), ([8, 8], 3, 8), ([8, 8], 2, 4), ([16, 16], 2, 8)] {
        for tiles in [2u32, 3] {
            let (br, bc) = (threads[1] * 8, threads[0] * 8);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 16 * tiles, n: 2 * bc };
            let base = Config { tile: Tile { rows: 8, cols: 8 }, threads, depth: 16, group, stages, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 0, shift_a: group == 8, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
            let fixed = Config { ports: true, stay_all: true, ..base };
            let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &fixed)) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(vi0_arch::champmm::Error::Registers { .. }), _) => continue,
                (x, y) => panic!("{fixed:?}: {:?} {:?}", x.err(), y.err()),
            };
            let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
            let got = run(&mx, &b.words, g, bl, b.shared_bytes);
            for row in 0..mx.m {
                for col in 0..mx.n {
                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                    assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                }
            }
            assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
            check_waits(&b.words, &format!("{fixed:?}"));
            cases += 1;
        }
    }
    assert!(cases >= 4, "{cases}");
}

// THE BLOCK TILE 128 x 128 (16 x 16 threads), the CCommander's from 2026-11-28: every shared
// load and store without bank conflicts in the interpreter's count, the elements the processor's.
#[test]
fn block_tile_128_by_128() {
    use std::collections::BTreeMap;
    let mx = Matrices { a: A, b: B, c: C, m: 128, k: 16 * 3, n: 128 };
    let cfg = Config { tile: Tile { rows: 8, cols: 8 }, threads: [16, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 0, shift_a: true, ports: true, stay_all: true, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    let built = snipermm::build(&mx, &cfg).unwrap();
    let code = sm70sim::words_to_code(&built.words).unwrap();
    let (g, bl) = snipermm::grid(&mx, &cfg).unwrap();
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
    mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
    mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0));
    let (_, trace) = sm70sim::run_block_traced(&code, g, bl, [0, 0, 0], built.shared_bytes, &mut mem, &fma, 2_000_000_000).unwrap();
    let mut seen: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut warp_acc: BTreeMap<(u32, u32, u32), Vec<(u32, u8)>> = BTreeMap::new();
    for x in &trace {
        let k = seen.entry((x.pc, x.thread)).or_insert(0);
        warp_acc.entry((x.pc, *k, x.thread / 32)).or_default().push((x.byte, x.words));
        *k += 1;
    }
    let (mut waves, mut least) = (0u64, 0u64);
    for lanes in warp_acc.values() {
        let phase = 32 / lanes[0].1 as usize;
        for ph in lanes.chunks(phase) {
            let mut banks: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
            for &(byte, words) in ph {
                for w in 0..words as u32 {
                    banks.entry((byte / 4 + w) % 32).or_default().insert(byte / 4 + w);
                }
            }
            waves += banks.values().map(|s| s.len() as u64).max().unwrap_or(0);
        }
        least += (lanes.len() as u64).div_ceil(phase as u64);
    }
    println!("BLOCK 128 x 128: {} registers, {} bytes of shared memory, shared wavefronts {waves} for the least {least}", built.registers, built.shared_bytes);
    assert_eq!(waves, least);
    let got = run(&mx, &built.words, g, bl, built.shared_bytes);
    for row in 0..mx.m {
        for col in 0..mx.n {
            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
            assert_eq!(got[(row * mx.n + col) as usize], want, "C[{row}][{col}]");
        }
    }
}

// FIX 11: with `weak` every global load and store has the memory order bits 77..79 = 0 (as
// ptxas 12.4 gives a plain ld.global / st.global for sm_89: LDG.E word 2 = 0x0c1e1900, STG.E
// 0x0c101904), nothing else changes, and the elements are the processor's.
#[test]
fn weak_global_accesses() {
    let mx = Matrices { a: A, b: B, c: C, m: 256, k: 48, n: 256 };
    let base = Config { tile: Tile { rows: 8, cols: 8 }, threads: [16, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 2, shift_a: true, ports: true, stay_all: true, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    let fixed = Config { weak: true, ..base };
    let (a, b) = (snipermm::build(&mx, &base).unwrap(), snipermm::build(&mx, &fixed).unwrap());
    let (mut ldg, mut stg) = (0, 0);
    for (p, q) in a.words.chunks(4).zip(b.words.chunks(4)) {
        let op = p[0] & 0xFFF;
        if op == 0x981 || op == 0x986 {
            assert_eq!(p[2] >> 13 & 7, 7);
            assert_eq!(q[2] >> 13 & 7, 0);
            assert_eq!((p[0], p[1], p[2] & !(7 << 13), p[3]), (q[0], q[1], q[2], q[3]));
            if op == 0x981 { ldg += 1 } else { stg += 1 }
        } else {
            assert_eq!(p, q);
        }
    }
    assert!(ldg > 0 && stg == 64, "{ldg} {stg}");
    // The same fields as ptxas's weak LDG.E / STG.E, apart from the mem type 73..75 (ptxas's are
    // 32-bit) and bit 76, which ptxas sets on all its global loads and stores (weak and strong)
    // and VO's encoders do not (its meaning is not known here; left as it is).
    let ldg_word2 = b.words.chunks(4).find(|w| w[0] & 0xFFF == 0x981).unwrap()[2];
    assert_eq!(ldg_word2 & !(0xF << 9), 0x0c1e1900 & !(0xF << 9));
    let stg_word2 = b.words.chunks(4).find(|w| w[0] & 0xFFF == 0x986).unwrap()[2];
    assert_eq!(stg_word2 & !(0xFF | 0xF << 9), 0x0c101904 & !(0xFF | 0xF << 9));
    let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
    let got = run(&mx, &b.words, g, bl, b.shared_bytes);
    for row in 0..mx.m {
        for col in 0..mx.n {
            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
            assert_eq!(got[(row * mx.n + col) as usize], want, "C[{row}][{col}]");
        }
    }
}

// OCCUPANCY VARIANTS (2026-11-28): two fragment sets, the 12-warp (8 x 8, 8 x 16 threads) and
// 16-warp (8 x 4, 32 x 16 threads) shapes: the elements the processor's, the waits checked, no
// local-memory instruction (no spill).
#[test]
fn occupancy_variants() {
    for (rows, cols, threads) in [(8u8, 8u8, [16u32, 16u32]), (8, 8, [8, 16]), (8, 4, [32, 16])] {
        let (br, bc) = (threads[1] * rows as u32, threads[0] * cols as u32);
        let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 48, n: 2 * bc };
        let cfg = Config { tile: Tile { rows, cols }, threads, depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: cols == 8, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 2, shift_a: true, ports: true, stay_all: true, weak: true, frag2: true, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
        let built = snipermm::build(&mx, &cfg).unwrap();
        assert!(built.words.chunks(4).all(|w| !matches!(w[0] & 0xFFF, 0x983 | 0x987)), "local memory in {cfg:?}");
        let (g, bl) = snipermm::grid(&mx, &cfg).unwrap();
        let got = run(&mx, &built.words, g, bl, built.shared_bytes);
        for row in 0..mx.m {
            for col in 0..mx.n {
                let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                assert_eq!(got[(row * mx.n + col) as usize], want, "{rows}x{cols} {threads:?}: C[{row}][{col}]");
            }
        }
        check_waits(&built.words, &format!("{cfg:?}"));
    }
}

// FIX 12: one lap a tile: the elements the processor's (2 and 3 stages, both thread shapes), the
// same C as with laps, the waits checked, no branch inside the tile's steps, and only the tile's
// first step's loads sent right before their multiply-adds.
#[test]
fn one_lap_a_tile() {
    let mut cases = 0;
    for (threads, stages) in [([16u32, 16u32], 2u32), ([8, 16], 2), ([8, 8], 3), ([16, 16], 3)] {
        for tiles in [2u32, 3] {
            let (br, bc) = (threads[1] * 8, threads[0] * 8);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 16 * tiles, n: 2 * bc };
            let base = Config { tile: Tile { rows: 8, cols: 8 }, threads, depth: 16, group: 8, stages, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 2, shift_a: true, ports: true, stay_all: true, weak: true, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
            let fixed = Config { unroll: true, ..base };
            let (a, b) = match (snipermm::build(&mx, &base), snipermm::build(&mx, &fixed)) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(vi0_arch::champmm::Error::Registers { .. }), _) | (Err(vi0_arch::champmm::Error::Offset { .. }), _) => continue,
                (x, y) => panic!("{fixed:?}: {:?} {:?}", x.err(), y.err()),
            };
            assert_eq!(b.group_multiply_adds, a.group_multiply_adds);
            let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
            let got = run(&mx, &b.words, g, bl, b.shared_bytes);
            for row in 0..mx.m {
                for col in 0..mx.n {
                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                    assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                }
            }
            assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
            check_waits(&b.words, &format!("{fixed:?}"));
            cases += 1;
        }
    }
    assert!(cases >= 4, "{cases}");
}

// FIX 13: the short-scoreboard waits gone: the elements the processor's, the same C as without
// it; every shared store but a put's first waits for nothing, every global load of an ask waits
// for nothing, and every global load still has, between it and each earlier shared store that
// reads its registers, an instruction that waits on that store's read scoreboard.
#[test]
fn short_scoreboard_waits_gone() {
    use vi0_arch::sm70sched;
    for (threads, unroll) in [([16u32, 16u32], true), ([8, 16], false), ([8, 8], true)] {
        for tiles in [2u32, 3, 4] {
            let (br, bc) = (threads[1] * 8, threads[0] * 8);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 16 * tiles, n: 2 * bc };
            let base = Config { tile: Tile { rows: 8, cols: 8 }, threads, depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 2, shift_a: true, ports: true, stay_all: true, weak: true, frag2: false, unroll, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
            let fixed = Config { ssb: true, ..base };
            let (a, b) = (snipermm::build(&mx, &base).unwrap(), snipermm::build(&mx, &fixed).unwrap());
            let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
            let got = run(&mx, &b.words, g, bl, b.shared_bytes);
            for row in 0..mx.m {
                for col in 0..mx.n {
                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                    assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                }
            }
            assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
            check_waits(&b.words, &format!("{fixed:?}"));
            let code: Vec<[u32; 4]> = b.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
            let mut prev_sts = false;
            for (j, c) in code.iter().enumerate() {
                let d = sm70sched::read(c[3]);
                match c[0] & 0xFFF {
                    0x988 => {
                        if prev_sts {
                            assert_eq!(d.wait_mask, 0, "STS {j}");
                        }
                        assert_eq!(d.rd_bar, Some(3));
                        prev_sts = true;
                    }
                    0x918 => {}
                    0x981 => {
                        assert_eq!(d.wait_mask, 0, "LDG {j}");
                        assert_eq!(d.rd_bar, Some(2));
                        // Each earlier store reading one of its registers: a wait on 3 between, also around the loop.
                        let dst = c[0] >> 16 & 0xFF;
                        if let Some(q) = (0..j).rev().find(|&q| code[q][0] & 0xFFF == 0x988 && (dst..dst + 4).contains(&(code[q][1] & 0xFF))) {
                            assert!((q + 1..j).any(|z| sm70sched::read(code[z][3]).wait_mask >> 3 & 1 == 1), "LDG {j} after STS {q}");
                        }
                        prev_sts = false;
                    }
                    _ => prev_sts = false,
                }
            }
            // Around the tile loop: the branch before the loop's ask waits on all six.
            assert!(code.iter().any(|c| c[0] & 0xFFF == 0x947 && sm70sched::read(c[3]).wait_mask == 0x3F));
        }
    }
}

// FIX 14: the shared loads spread: the elements the processor's, the same C as without it, the
// waits checked, and inside the tile's steps no two shared loads in a row.
#[test]
fn shared_loads_spread() {
    for (threads, tile) in [([16u32, 16u32], (8u8, 8u8)), ([8, 16], (8, 8)), ([32, 16], (8, 4))] {
        for tiles in [2u32, 3] {
            let (br, bc) = (threads[1] * tile.0 as u32, threads[0] * tile.1 as u32);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 16 * tiles, n: 2 * bc };
            let base = Config { tile: Tile { rows: tile.0, cols: tile.1 }, threads, depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: tile.1 == 8, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 2, shift_a: true, ports: true, stay_all: true, weak: true, frag2: tile.1 == 4, unroll: true, ssb: true, spread: false, early: false, registers_floor: 0, trace: None };
            let fixed = Config { spread: true, ..base };
            let (a, b) = (snipermm::build(&mx, &base).unwrap(), snipermm::build(&mx, &fixed).unwrap());
            assert_eq!(a.words.len(), b.words.len());
            let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
            let got = run(&mx, &b.words, g, bl, b.shared_bytes);
            for row in 0..mx.m {
                for col in 0..mx.n {
                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                    assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                }
            }
            assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
            check_waits(&b.words, &format!("{fixed:?}"));
            let ops: Vec<u32> = b.words.chunks(4).map(|w| w[0] & 0xFFF).collect();
            let first_ffma = ops.iter().position(|&o| o == 0x223).unwrap();
            let last_ffma = ops.iter().rposition(|&o| o == 0x223).unwrap();
            assert!(ops[first_ffma..last_ffma].windows(2).all(|w| !(w[0] == 0x984 && w[1] == 0x984)), "{fixed:?}: two shared loads in a row");
        }
    }
}

// FIX 15: the tile's first shared loads early: the elements the processor's (2 to 4 tiles, so the
// last tile's predicated-off global loads are run), the same C as without it, the waits checked;
// in the tile loop no branch before the global loads, the loads under @P2, and the first of them
// waiting on scoreboard 3.
#[test]
fn first_loads_early() {
    use vi0_arch::sm70sched;
    for threads in [[16u32, 16u32], [8, 16], [8, 8]] {
        for tiles in [2u32, 3, 4] {
            let (br, bc) = (threads[1] * 8, threads[0] * 8);
            let mx = Matrices { a: A, b: B, c: C, m: 2 * br, k: 16 * tiles, n: 2 * bc };
            let base = Config { tile: Tile { rows: 8, cols: 8 }, threads, depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: true, stay: true, stores: true, raster: 2, shift_a: true, ports: true, stay_all: true, weak: true, frag2: false, unroll: true, ssb: true, spread: true, early: false, registers_floor: 0, trace: None };
            let fixed = Config { early: true, ..base };
            let (a, b) = (snipermm::build(&mx, &base).unwrap(), snipermm::build(&mx, &fixed).unwrap());
            let (g, bl) = snipermm::grid(&mx, &fixed).unwrap();
            let got = run(&mx, &b.words, g, bl, b.shared_bytes);
            for row in 0..mx.m {
                for col in 0..mx.n {
                    let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits();
                    assert_eq!(got[(row * mx.n + col) as usize], want, "{fixed:?}: C[{row}][{col}]");
                }
            }
            assert_eq!(got, run(&mx, &a.words, g, bl, a.shared_bytes));
            check_waits(&b.words, &format!("{fixed:?}"));
            let code: Vec<[u32; 4]> = b.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
            let ldg: Vec<usize> = (0..code.len()).filter(|&j| code[j][0] & 0xFFF == 0x981).collect();
            // The prologue's loads, then the loop's: under @P2, the first waiting on 3, after the tile's first LDS.
            let loop_ldg: Vec<usize> = ldg.iter().copied().filter(|&j| code[j][0] >> 12 & 0xF == 2).collect();
            assert!(!loop_ldg.is_empty(), "{fixed:?}");
            let f0 = loop_ldg[0];
            assert_eq!(sm70sched::read(code[f0][3]).wait_mask, 1 << 3);
            assert!(code[..f0].iter().rev().take(16).any(|c| c[0] & 0xFFF == 0x984), "{fixed:?}: no LDS just before the global loads");
            let bars: Vec<usize> = (0..f0).filter(|&j| code[j][0] & 0xFFF == 0xB1D).collect();
            assert!(!(*bars.last().unwrap()..f0).any(|j| code[j][0] & 0xFFF == 0x947), "{fixed:?}: a branch before the global loads");
        }
    }
}
