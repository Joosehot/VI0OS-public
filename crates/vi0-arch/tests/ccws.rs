// EVERY MAN'S RIGHTS (vi0_arch::ccws) in the interpreter: every element of C against the
// processor (bit for bit), for 2 and 4 buffers, one whole-block barrier or named barriers, 1 to 9
// tiles (fewer tiles than buffers, and both ends of the ring); each with the copies landing as
// early and as late as the card may let them, and the threads run first to last and last to
// first. And the new instructions' words against ptxas 12.4's.
use vi0_arch::ccws::{self, Config};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::fpmatmul;
use vi0_arch::sm70sim::{self, Options, Sparse};
use vi0_arch::sm80async as asy;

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

fn run(mx: &Matrices, built: &ccws::Built, opts: Options) -> Vec<u32> {
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
    mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
    mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0xDEAD_BEEF));
    let code = sm70sim::words_to_code(&built.words).unwrap();
    for x in 0..built.grid[0] {
        sm70sim::run_block_with(&code, built.grid, built.block, [x, 0, 0], built.shared_bytes, &mut mem, &fma, 2_000_000_000, opts).unwrap();
    }
    (0..mx.m as u64 * mx.n as u64).map(|i| mem.word(mx.c + 4 * i).unwrap()).collect()
}

#[test]
fn every_element_is_the_processor_s() {
    for stages in [2u32, 4] {
        for (named, mbar) in [(false, false), (true, false), (false, true)] {
            for tiles in [1u32, 2, 3, 4, 5, 9] {
                let mx = Matrices { a: A, b: B, c: C, m: 256, k: 16 * tiles, n: 256 };
                let cfg = Config { stages, named, mbar, raster: 2, persistent: None, selfcopy: false, ahead: 1, spread: false, prefetch: false, loads_first: false, no_stay: false };
                let built = ccws::build(&mx, &cfg).unwrap();
                let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
                for (early, reverse) in [(false, false), (true, false), (false, true), (true, true)] {
                    let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: if mbar { Some(64) } else { None } });
                    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                        panic!("{cfg:?}, {tiles} tiles, early {early}, reverse {reverse}: C[{}][{}] = {:#010x}, the processor's {:#010x}", i as u32 / mx.n, i as u32 % mx.n, got[i], want[i]);
                    }
                }
                if tiles == 9 {
                    println!("EMR {cfg:?}: {} instructions, {} registers, {} bytes of shared memory, {} barriers", built.words.len() / 4, built.registers, built.shared_bytes, built.barriers);
                }
            }
        }
    }
}

// The words ptxas 12.4 gave (sm_89, nvdisasm -hex), 2026-11-29. LDGSTS: ptxas has UR4 (its
// memory descriptor) at bits 64..70; VO puts URZ (63) there, as its LDG and STG.
#[test]
fn the_words_are_ptxas_s() {
    let l = asy::ldgsts_128(9, 0x10, 2, 0x10).unwrap();
    assert_eq!([l[0], l[1], l[2] & !0x3F], [0x0209_7fae, 0x0001_0010, 0x0b90_1c40]);
    assert_eq!(l[2] & 0x3F, 63);
    let l = asy::ldgsts_128(9, 0x7f0, 4, 0).unwrap();
    assert_eq!([l[0], l[1]], [0x0409_7fae, 0x007f_0000]);
    assert_eq!(asy::ldgdepbar(), [0x0000_79af, 0, 0, 0x000e_2200]);
    assert_eq!(asy::depbar_le(0).unwrap(), [0x0000_791a, 0x0000_8000, 0, 0x000f_c800]);
    assert_eq!(asy::depbar_le(2).unwrap()[1], 0x0000_8080);
    assert_eq!(asy::depbar_le(3).unwrap()[1], 0x0000_80c0);
    assert_eq!(asy::bar_arv(1, 288).unwrap(), [0x0000_7b1d, 0x0044_8000, 0x0000_2000, 0x000f_ec00]);
    assert_eq!(asy::bar_sync(2, 256).unwrap(), [0x0000_7b1d, 0x0084_0000, 0x0001_0000, 0x000f_ec00]);
    assert_eq!(asy::bar_sync(3, 64).unwrap()[1], 0x00c1_0000);
    assert_eq!(asy::bar_arv(4, 256).unwrap()[1], 0x0104_0000);
    assert_eq!(asy::bar_sync(1, 288).unwrap()[1], 0x0044_8000);
}

// A kernel that waits at a named barrier nobody fills is a deadlock in the interpreter, not a hang.
#[test]
fn a_barrier_never_filled_is_a_deadlock() {
    let mut l = vec![asy::bar_sync(1, 64).unwrap(), vi0_arch::sm70::exit()];
    vi0_arch::sm70sync::finish(&mut l).unwrap();
    let words: Vec<u32> = l.iter().flatten().copied().collect();
    let code = sm70sim::words_to_code(&words).unwrap();
    let mut mem = Sparse::new();
    let r = sm70sim::run_block_with(&code, [1, 1, 1], [32, 1, 1], [0, 0, 0], 0, &mut mem, &fma, 1_000_000, Options::default());
    assert!(matches!(r, Err(sm70sim::Error::Deadlock { .. })), "{r:?}");
}


// STEP 4, PERSISTENT: a few blocks take every block tile from the counter at C + 4 m n; every
// element is the processor's (C starts poisoned, so a tile skipped shows), and after each of two
// launches the counter is back at 0 (it wrapped: tiles + blocks takes).
#[test]
fn persistent_blocks_take_every_tile_once() {
    for (named, mbar) in [(false, false), (true, false), (false, true)] {
        for blocks in [1u32, 3, 4, 7] {
            for tiles in [1u32, 2, 5] {
                let mx = Matrices { a: A, b: B, c: C, m: 256, k: 16 * tiles, n: 256 };
                let cfg = Config { stages: 4, named, mbar, raster: 2, persistent: Some(blocks), selfcopy: false, ahead: 1, spread: false, prefetch: false, loads_first: false, no_stay: false };
                let built = ccws::build(&mx, &cfg).unwrap();
                assert_eq!(built.grid, [blocks, 1, 1]);
                let counter = mx.c + 4 * mx.m as u64 * mx.n as u64;
                let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
                for (early, reverse) in [(false, false), (true, true)] {
                    let mut mem = Sparse::new();
                    mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
                    mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
                    mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0xDEAD_BEEF));
                    mem.fill(counter, &[0]);
                    let code = sm70sim::words_to_code(&built.words).unwrap();
                    for launch in 0..2 {
                        for x in 0..blocks {
                            sm70sim::run_block_with(&code, built.grid, built.block, [x, 0, 0], built.shared_bytes, &mut mem, &fma, 4_000_000_000, Options { early_copies: early, reverse, quantum: if mbar { Some(64) } else { None } }).unwrap();
                        }
                        let got: Vec<u32> = (0..mx.m as u64 * mx.n as u64).map(|i| mem.word(mx.c + 4 * i).unwrap()).collect();
                        if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                            panic!("{cfg:?}, {tiles} tiles, launch {launch}: C[{}][{}] = {:#010x}, the processor's {:#010x}", i as u32 / mx.n, i as u32 % mx.n, got[i], want[i]);
                        }
                        assert_eq!(mem.word(counter), Some(0), "{cfg:?}: the counter after launch {launch}");
                        mem.fill(mx.c, &vec![0xDEAD_BEEF; (mx.m * mx.n) as usize]);
                    }
                }
            }
        }
    }
}

// THE INNER BELT: no producer; every warp copies its share of tile t + 2 among its FFMAs into 3
// buffers; the fragments 1 or 2 steps ahead, before or among the FFMAs. Every element the
// processor's, copies early and late, threads both ways, 1 to 9 tiles.
#[test]
fn the_inner_belt() {
    for (ahead, prefetch) in [(1u32, false), (2, false), (1, true)] {
        for spread in [false, true] {
            for tiles in [1u32, 2, 3, 4, 5, 9] {
                let mx = Matrices { a: A, b: B, c: C, m: 256, k: 16 * tiles, n: 256 };
                let cfg = Config { stages: if prefetch { 4 } else { 3 }, named: false, mbar: false, raster: 2, persistent: None, selfcopy: true, ahead, spread, prefetch, loads_first: false, no_stay: false };
                let built = ccws::build(&mx, &cfg).unwrap();
                let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
                for (early, reverse) in [(false, false), (true, false), (false, true), (true, true)] {
                    let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
                    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                        panic!("{cfg:?}, {tiles} tiles, early {early}, reverse {reverse}: C[{}][{}] = {:#010x}, the processor's {:#010x}", i as u32 / mx.n, i as u32 % mx.n, got[i], want[i]);
                    }
                }
                if tiles == 9 {
                    println!("BELT {cfg:?}: {} instructions, {} registers, {} bytes of shared memory", built.words.len() / 4, built.registers, built.shared_bytes);
                }
            }
        }
    }
}

// ENERGY variants of the inner belt: loads and copies before each step's first FFMA (reuse kept),
// no stay, blocks in groups of 1, 2 rows: every element the processor's.
#[test]
fn the_inner_belt_energy_variants() {
    for (loads_first, no_stay, raster) in [(true, false, 2u32), (false, true, 2), (false, false, 1), (true, true, 2)] {
        for tiles in [1u32, 2, 3, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 256, k: 16 * tiles, n: 256 };
            let cfg = Config { stages: 3, named: false, mbar: false, raster, persistent: None, selfcopy: true, ahead: 1, spread: false, prefetch: false, loads_first, no_stay };
            let built = ccws::build(&mx, &cfg).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            for (early, reverse) in [(false, false), (true, true)] {
                let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
                assert!(got == want, "{cfg:?}, {tiles} tiles, early {early}, reverse {reverse}");
            }
        }
    }
}
