//! GOLDEN's fixes (2026-11-30) in the interpreter: every word of C the processor's.
//! 75652080 = GOLDEN with 1 NOP before the loop (its top back at slot 7 of its line);
//! 209869808 = that + the half tile's shared move in the copies' offset (134217728).
use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::fpmatmul;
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

#[test]
fn golden_fixes_are_the_processor_s() {
    for knob in [75652080u32, 209869808, 377641968] {
        for k in [64u32, 96] {
            let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 256, k, n: 512 };
            let built = ccshape::build(&mx, &Shape { raster: 2, knob, ..Shape::GOLDEN }).unwrap();
            let mut mem = Sparse::new();
            mem.rule(mx.a, 4 * (mx.m * mx.k) as u64, Box::new(|i| av(i).to_bits()));
            mem.rule(mx.b, 4 * (mx.k * mx.n) as u64, Box::new(|i| bv(i).to_bits()));
            mem.rule(mx.c, 4 * (mx.m * mx.n) as u64, Box::new(|_| 0xDEAD_BEEF));
            let code = sm70sim::words_to_code(&built.words).unwrap();
            for (early, reverse) in [(true, false), (false, true)] {
                for x in 0..built.grid[0] {
                    sm70sim::run_block_with(&code, built.grid, built.block, [x, 0, 0], built.shared_bytes, &mut mem, &fma, 4_000_000_000, Options { early_copies: early, reverse, quantum: None }).unwrap();
                }
                let got: Vec<u32> = (0..(mx.m * mx.n) as u64).map(|i| mem.word(mx.c + 4 * i).unwrap()).collect();
                let want: Vec<u32> = (0..mx.m).flat_map(|r| (0..mx.n).map(move |c| (r, c))).map(|(r, c)| fpmatmul::element(&av, &bv, mx.k, mx.n, r, c, 1, &fma).to_bits()).collect();
                let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                assert_eq!(bad, 0, "knob {knob} k {k} early {early} reverse {reverse}");
            }
        }
    }
}
