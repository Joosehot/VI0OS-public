// THE TILE-SHAPE SWEEP (vi0_arch::ccshape) in the interpreter: with the champion's shape the words
// are the champion's (`ccws`, --belt --banks --l2); every shape of the sweep that fits gives
// every element of C bit for bit the processor's, 1 to 3 tiles, copies early and late, threads
// both ways.
use vi0_arch::ccshape::{self, Shape};
use vi0_arch::ccws::{self, Config};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::fpmatmul;
use vi0_arch::sm70sim::{self, Options, Sparse};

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
        sm70sim::run_block_with(&code, built.grid, built.block, [x, 0, 0], built.shared_bytes, &mut mem, &fma, 4_000_000_000, opts).unwrap();
    }
    (0..mx.m as u64 * mx.n as u64).map(|i| mem.word(mx.c + 4 * i).unwrap()).collect()
}

/// The sweep: block tiles x depths, each with its default warp (whole thread rows), and the warp
/// shapes of 16 x 16 threads.
fn shapes() -> Vec<Shape> {
    let mut v = Vec::new();
    for (bm, bn, tm, tn) in [(128u32, 128u32, 8u32, 8u32), (128, 256, 8, 16), (256, 128, 16, 8), (64, 256, 8, 8), (256, 64, 8, 8)] {
        for bk in [8u32, 16, 32] {
            let tx = bn / tn;
            let wc = tx.min(32);
            v.push(Shape { bm, bn, bk, tm, tn, wr: 32 / wc, wc, raster: 2, knob: 0 });
        }
    }
    for (bm, bn, tm, tn) in [(128u32, 128u32, 8u32, 8u32), (128, 256, 8, 16), (256, 128, 16, 8), (64, 256, 8, 8), (256, 64, 8, 8)] {
        for (wr, wc) in [(1u32, 32u32), (2, 16), (4, 8), (8, 4), (16, 2)] {
            let (ty, tx) = (bm / tm, bn / tn);
            if wc < tx.min(32) && tx % wc == 0 && ty % wr == 0 {
                v.push(Shape { bm, bn, bk: 16, tm, tn, wr, wc, raster: 2, knob: 0 });
            }
        }
    }
    v
}

#[test]
fn the_champion_s_shape_is_the_champion() {
    let mx = Matrices { a: A, b: B, c: C, m: 256, k: 48, n: 256 };
    let cfg = Config { stages: 3, named: false, mbar: false, raster: 2, persistent: None, selfcopy: true, ahead: 1, spread: false, prefetch: false, banks: true, l2: true };
    let want = ccws::build(&mx, &cfg).unwrap();
    let got = ccshape::build(&mx, &Shape { raster: 2, knob: 8, ..Shape::CHAMPION }).unwrap();
    assert_eq!(got.registers, want.registers);
    assert_eq!(got.shared_bytes, want.shared_bytes);
    assert_eq!(got.grid, want.grid);
    assert_eq!(got.block, want.block);
    assert!(got.words == want.words, "the words differ from instruction {:?}", (0..got.words.len().min(want.words.len())).find(|&i| got.words[i] != want.words[i]).map(|i| i / 4));
}

#[test]
fn every_shape_that_fits_is_the_processor_s() {
    for sh in shapes() {
        let plan = match ccshape::plan(&sh) {
            Ok(p) => p,
            Err(err) => {
                println!("SHAPE {}: does not fit: {err}", sh.name());
                continue;
            }
        };
        println!("SHAPE {}: {} registers, {} bytes of shared memory, a by {} words, {} + {} copies a tile", sh.name(), plan.registers, 3 * plan.stage, plan.g, plan.n_a, plan.n_b);
        for tiles in [1u32, 2, 3] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * tiles, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            for (early, reverse) in [(false, false), (true, true)] {
                let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
                if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                    panic!("{}, {tiles} tiles, early {early}, reverse {reverse}: C[{}][{}] = {:#010x}, the processor's {:#010x}", sh.name(), i as u32 / mx.n, i as u32 % mx.n, got[i], want[i]);
                }
            }
        }
    }
}

// The race experiments (knob 1, 2, 4 and all): still every element the processor's.
#[test]
fn the_race_knobs_are_the_processor_s() {
    for knob in [1u32, 2, 4, 7] {
        for sh in [Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 2, knob }, Shape { bm: 256, bn: 128, bk: 8, tm: 16, tn: 8, wr: 2, wc: 16, raster: 2, knob }] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * 3, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {knob}", sh.name());
        }
    }
}

#[test]
fn the_2026_11_30_knobs_are_the_processor_s() {
    // 16 unpadded A rows, 32 unpadded B rows, 64 loads among the FFMAs, 128 STG.E.128; each
    // alone, then all four; on the champion's shape and two others.
    for knob in [16u32, 32, 64, 128, 16 | 32 | 64 | 128] {
        for sh in [
            Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 2, knob },
            Shape { bm: 128, bn: 128, bk: 16, tm: 8, tn: 8, wr: 2, wc: 16, raster: 2, knob },
            Shape { bm: 256, bn: 128, bk: 16, tm: 16, tn: 8, wr: 2, wc: 16, raster: 2, knob },
        ] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * 3, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {knob}", sh.name());
        }
    }
}

#[test]
fn the_second_2026_11_30_knobs_are_the_processor_s() {
    // 256 next tile's loads in the last step, 512 reuse over a load, 1024 three tiles a pass,
    // 2048 copy pointers low (a by LDS.128); alone, with the champion's 240, and all; 3, 4 and 5
    // tiles (1024 leaves after tile 1 or 2 of a pass).
    for knob in [256u32, 512 | 64, 1024, 2048, 240 | 256, 240 | 512, 240 | 1024, 240 | 2048, 240 | 256 | 512 | 1024 | 2048, 240 | 256 | 1024] {
        for sh in [
            Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 2, knob },
            Shape { bm: 128, bn: 256, bk: 16, tm: 8, tn: 16, wr: 2, wc: 16, raster: 2, knob },
        ] {
            for t in [3u32, 4, 5] {
                let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
                // (Knob 2048 at depth 16 refused before 2026-11-30's half pointers; now it builds
                // and must be right like every other knob.)
                let built = match ccshape::build(&mx, &sh) {
                    Ok(b) => b,
                    Err(err) => panic!("{} knob {knob}: {err}", sh.name()),
                };
                let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
                let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
                assert!(got == want, "{} knob {knob} tiles {t}", sh.name());
            }
        }
    }
}

#[test]
fn the_depth_16_combinations_are_the_processor_s() {
    for knob in [240u32 | 256 | 512, 240 | 512 | 1024, 240 | 256 | 512 | 1024] {
        let sh = Shape { bm: 128, bn: 256, bk: 16, tm: 8, tn: 16, wr: 2, wc: 16, raster: 2, knob };
        for t in [3u32, 4, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {knob} tiles {t}", sh.name());
        }
    }
}

#[test]
fn bananadial_is_128x256x16_knob_240() {
    let mx = Matrices { a: A, b: B, c: C, m: 8192, k: 8192, n: 8192 };
    let named = ccshape::build(&mx, &Shape::BANANADIAL).unwrap();
    let spelled = ccshape::build(&mx, &Shape { bm: 128, bn: 256, bk: 16, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob: 240 }).unwrap();
    assert_eq!(named.words, spelled.words);
}

#[test]
fn the_clock_knobs_are_the_processor_s() {
    // 4096 B evict_normal, 8192 C stores evict-first, 16384 A evict_last 0.75; on BANANADIAL, alone,
    // together, and with knob 256.
    for extra in [4096u32, 8192, 16384, 4096 | 8192 | 16384, 256 | 4096, 256 | 4096 | 8192 | 16384, 16384 | 4096, 16384 | 8192, 16384 | 256 | 4096] {
        let sh = Shape { knob: Shape::BANANADIAL.knob | extra, raster: 2, ..Shape::BANANADIAL };
        let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * 4, n: 2 * sh.bn };
        let built = ccshape::build(&mx, &sh).unwrap();
        let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
        let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
        assert!(got == want, "{} knob {}", sh.name(), sh.knob);
    }
}

#[test]
fn the_halves_are_the_processor_s() {
    // Knob 32768 (a tile in two halves) on BANANADIAL, with and without the champion's 256 /
    // 4096 / 16384 and with 512; 3, 4 and 5 tiles.
    for extra in [32768u32, 32768 | 256 | 4096 | 16384, 32768 | 256 | 4096 | 16384 | 512, 32768 | 512] {
        let sh = Shape { knob: Shape::BANANADIAL.knob | extra, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 4, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {} tiles {t}", sh.name(), sh.knob);
        }
    }
}

#[test]
fn the_champion_with_warp_4x8_is_the_processor_s() {
    // Lighter fix 4: the champion 20976 with warp 4 x 8 (half the B bytes a warp reads a step).
    let sh = Shape { knob: 20976, wr: 4, wc: 8, raster: 2, ..Shape::BANANADIAL };
    for t in [3u32, 4] {
        let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
        let built = ccshape::build(&mx, &sh).unwrap();
        let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
        let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
        assert!(got == want, "{} knob {} tiles {t}", sh.name(), sh.knob);
    }
}

#[test]
fn the_swizzle_is_the_processor_s() {
    // Lighter fix 5: knob 65536 (A's quads swizzled) on the champion 20976, warp 4x8 and 2x16,
    // and with the halves (32768); 3, 4 and 5 tiles.
    for (wr, wc, extra) in [(4u32, 8u32, 0u32), (2, 16, 0), (4, 8, 32768), (4, 8, 512)] {
        let sh = Shape { knob: 20976 | 65536 | extra, wr, wc, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 4, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {} tiles {t}", sh.name(), sh.knob);
        }
    }
}

#[test]
fn four_buffers_are_the_processor_s() {
    // Knob 131072 (4 shared buffers) on the champion 20976, alone and with the halves / swizzle;
    // 3, 4, 5 and 6 tiles (the rotation wraps).
    for (wr, wc, extra) in [(2u32, 16u32, 0u32), (2, 16, 32768), (4, 8, 65536), (2, 16, 512)] {
        let sh = Shape { knob: 20976 | 131072 | extra, wr, wc, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 4, 5, 6] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            assert_eq!(built.shared_bytes, 4 * ccshape::plan(&sh).unwrap().stage);
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {} tiles {t}", sh.name(), sh.knob);
        }
    }
}

#[test]
fn the_split_barrier_is_the_processor_s() {
    // Knob 262144 (full / empty mbarriers, no BAR or DEPBAR in the loop) on 20976 + 4 buffers;
    // with the swizzle (warp 4x8) and 512; 3..10 tiles (the phases flip every 4); copies landing
    // at once or only when the arrive is reached; warps in order or reversed.
    for (wr, wc, extra) in [(2u32, 16u32, 0u32), (4, 8, 65536), (2, 16, 512)] {
        let sh = Shape { knob: 20976 | 131072 | 262144 | extra, wr, wc, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 5, 9, 10] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            for (early, reverse) in [(true, true), (false, false), (false, true)] {
                // Threads wait by polling shared memory: the interpreter must switch between them.
                let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: Some(200) });
                assert!(got == want, "{} knob {} tiles {t} early {early} reverse {reverse}", sh.name(), sh.knob);
            }
        }
    }
}

#[test]
fn lds128_a_at_depth_16_is_the_processor_s() {
    // Knob 2048 at depth 16 (half pointers: 3 pairs kept, moved on at the tile's middle): a by
    // LDS.128; on the champion 20976, with 4 buffers, with 512; 3, 4 and 5 tiles.
    for extra in [2048u32, 2048 | 131072, 2048 | 512, 2048 | 131072 | 512] {
        let sh = Shape { knob: 20976 | extra, raster: 2, ..Shape::BANANADIAL };
        let p = ccshape::plan(&sh).unwrap();
        assert_eq!((p.g, p.half_ptrs, p.registers), (4, true, 250), "{}", sh.knob);
        for t in [3u32, 4, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            for (early, reverse) in [(true, true), (false, false)] {
                let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
                assert!(got == want, "{} knob {} tiles {t} early {early}", sh.name(), sh.knob);
            }
        }
    }
}

#[test]
fn loads_over_more_rows_are_the_processor_s() {
    // Knob 524288 (a step's loads over rows 0 .. tm - 2) on 20976, with 2048 and with 4 buffers;
    // 3, 4 and 5 tiles.
    for extra in [524288u32, 524288 | 2048, 524288 | 131072] {
        let sh = Shape { knob: 20976 | extra, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 4, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {} tiles {t}", sh.name(), sh.knob);
        }
    }
}

#[test]
fn an_unknown_knob_bit_is_refused() {
    let sh = Shape { knob: 20976 | (1 << 30), ..Shape::BANANADIAL };
    assert!(ccshape::plan(&sh).is_err());
    assert!(ccshape::plan(&Shape { knob: 20976, ..Shape::BANANADIAL }).is_ok());
}

#[test]
fn the_line_end_switch_and_the_serpentine_raster_are_the_processor_s() {
    // Knob 1048576 (stay bit off at every line's last instruction) and 2097152 (odd raster
    // groups' columns backwards) on 20976; 2 x 4 block tiles in groups of 2 rows, so a group's
    // columns really reverse; 3 and 4 tiles.
    for extra in [1048576u32, 2097152, 1048576 | 2097152] {
        let sh = Shape { knob: 20976 | extra, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 4] {
            let mx = Matrices { a: A, b: B, c: C, m: 4 * sh.bm, k: sh.bk * t, n: 4 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
            assert!(got == want, "{} knob {} tiles {t}", sh.name(), sh.knob);
        }
    }
}

#[test]
fn the_later_barrier_is_the_processor_s() {
    // Knob 4194304 (the barrier before row 2 of step bk - 1, the next tile's loads after it) on
    // 20976, with 4 buffers and with 524288; 3, 4 and 5 tiles; copies landing early or late.
    for extra in [4194304u32, 4194304 | 131072, 4194304 | 524288] {
        let sh = Shape { knob: 20976 | extra, raster: 2, ..Shape::BANANADIAL };
        for t in [3u32, 4, 5] {
            let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
            let built = ccshape::build(&mx, &sh).unwrap();
            let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
            for (early, reverse) in [(true, true), (false, false)] {
                let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
                assert!(got == want, "{} knob {} tiles {t} early {early}", sh.name(), sh.knob);
            }
        }
    }
}

#[test]
fn the_loop_padding_moves_the_loop_and_stays_right() {
    // Knobs 8388608 / 16777216 / 33554432: 0..7 NOPs before the loop; the loop moves by that many
    // instructions, the result stays the processor's.
    let mx8 = Matrices { a: A, b: B, c: C, m: 8192, k: 8192, n: 8192 };
    let base = ccshape::build(&mx8, &Shape { knob: 20976, ..Shape::BANANADIAL }).unwrap().words.len() / 4;
    for pad in 0u32..8 {
        let sh = Shape { knob: 20976 | pad << 23, raster: 2, ..Shape::BANANADIAL };
        let len = ccshape::build(&mx8, &Shape { raster: 8, ..sh }).unwrap().words.len() / 4;
        assert_eq!(len, base + pad as usize);
        let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * 3, n: 2 * sh.bn };
        let built = ccshape::build(&mx, &sh).unwrap();
        let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
        let got = run(&mx, &built, Options { early_copies: true, reverse: true, quantum: None });
        assert!(got == want, "pad {pad}");
    }
}

#[test]
fn depth_4_with_the_champion_s_knobs_is_the_processor_s() {
    // The L0 test of 2026-11-30: 128x256x4 with knob 20976 (a 9 KB loop); 3, 4, 5 tiles, copies
    // early or late (A has 128 chunks a tile: the second half of the threads copies the first's).
    let sh = Shape { bk: 4, knob: 20976, raster: 2, ..Shape::BANANADIAL };
    for t in [3u32, 4, 5] {
        let mx = Matrices { a: A, b: B, c: C, m: 2 * sh.bm, k: sh.bk * t, n: 2 * sh.bn };
        let built = ccshape::build(&mx, &sh).unwrap();
        let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
        for (early, reverse) in [(true, true), (false, false)] {
            let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
            assert!(got == want, "{} tiles {t} early {early}", sh.name());
        }
    }
}
