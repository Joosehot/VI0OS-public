//! cclong (the long-loop transplant) starts as the champion: the same words for the champion's
//! knob, so every step later is a change against a known start.
use vi0_arch::{ccshape, cclong};
use vi0_arch::fpkernels::Matrices;

#[test]
fn cclong_starts_as_the_champion() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let champ = ccshape::build(&mx, &ccshape::Shape { knob: 20976, ..ccshape::Shape::BANANADIAL }).unwrap();
    let s = ccshape::Shape::BANANADIAL;
    let long = cclong::build(&mx, &cclong::Shape { bm: s.bm, bn: s.bn, bk: s.bk, tm: s.tm, tn: s.tn, wr: s.wr, wc: s.wc, raster: s.raster, knob: 20976 }).unwrap();
    assert_eq!(champ.words, long.words);
    assert_eq!((champ.registers, champ.shared_bytes), (long.registers, long.shared_bytes));
}

// The combination (2026-11-30): the champion 41966064 + knob 512 (reuse over the loads) + 131072
// (four buffers) + 2097152 (serpentine raster) = 44194800, and 49970167 (every knob that goes
// with 2048 but 8: + 1, 2, 4, 8192, 524288, 1048576, 4194304), in the interpreter: every element of
// C bit for bit the processor's, 4 tiles, 2 x 2 blocks, copies early and late, threads both ways.
use vi0_arch::{ccws, fpmatmul};
use vi0_arch::sm70sim::{self, Options, Sparse};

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

#[test]
fn the_combinations_are_right() {
  for knob in [44194800u32, 49970167, 50035703, 42097648] {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 256, k: 64, n: 512 };
    let s = ccshape::Shape::BANANADIAL;
    let built = cclong::build(&mx, &cclong::Shape { bm: s.bm, bn: s.bn, bk: s.bk, tm: s.tm, tn: s.tn, wr: s.wr, wc: s.wc, raster: 2, knob }).unwrap();
    let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
    for (early, reverse) in [(true, false), (false, true)] {
        let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
        let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        assert_eq!(bad, 0, "knob {knob} early {early} reverse {reverse}: {bad} wrong words");
    }
}
}

// Step 3 (2026-11-30): step 2 + the split barrier (262144) with knob 2048 (its registers moved to
// R18, R19, R248..R250) = 42359792. Interleaved warps (quantum 200), as the mbarrier tests need.
#[test]
fn step_3_the_split_barrier_with_2048_is_right() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 256, k: 96, n: 512 };
    let s = ccshape::Shape::BANANADIAL;
    let built = cclong::build(&mx, &cclong::Shape { bm: s.bm, bn: s.bn, bk: s.bk, tm: s.tm, tn: s.tn, wr: s.wr, wc: s.wc, raster: 2, knob: 42359792 }).unwrap();
    assert!(built.registers <= 255);
    let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
    for (early, reverse) in [(true, false), (false, true)] {
        let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: Some(200) });
        let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        assert_eq!(bad, 0, "early {early} reverse {reverse}: {bad} wrong words");
    }
}

// Nuome's idea (golden_ffma, 2026-11-30): step 2 (42097648, four buffers) + the body written out
// for the 4 buffers (1024) = 42098672: 4 tiles (whole passes, one counter a pass) and 6 tiles (a
// pass left after 2 tiles).
#[test]
fn the_body_for_four_buffers_is_right() {
  for knob in [42098672u32, 109206512, 111303664] {
    let s = ccshape::Shape::BANANADIAL;
    for k in [64u32, 96] {
        let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 256, k, n: 512 };
        let built = cclong::build(&mx, &cclong::Shape { bm: s.bm, bn: s.bn, bk: s.bk, tm: s.tm, tn: s.tn, wr: s.wr, wc: s.wc, raster: 2, knob }).unwrap();
        let want: Vec<u32> = (0..mx.m).flat_map(|row| (0..mx.n).map(move |col| (row, col))).map(|(row, col)| fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, 1, &fma).to_bits()).collect();
        for (early, reverse) in [(true, false), (false, true)] {
            let got = run(&mx, &built, Options { early_copies: early, reverse, quantum: None });
            let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(bad, 0, "knob {knob} k {k} early {early} reverse {reverse}: {bad} wrong words");
        }
    }
}
}
