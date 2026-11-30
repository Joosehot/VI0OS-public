//! THE SMALL GOLDEN CASE (2026-11-30, for Nuome): the champion's kernel (ccshape, knob 41966064,
//! tile 128x256x16, thread 8x16, warp 2x16) on 256 x 256 x 256 in the interpreter; every word of
//! C against the processor's sequential fma sum, then A, B and C written as raw little-endian f32
//! (row-major) to the folder in GOLDEN_OUT when it is set. Raster 2 instead of the champion's 8
//! (256 / 128 = 2 block rows; the raster orders the blocks, not a word of any sum).
use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::fpmatmul;
use vi0_arch::sm70sim::{self, Options, Sparse};

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
// ncuhost's values (tools/ncuhost/src/main.rs `value`): A salt 0x1111, B salt 0x2222.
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
fn the_small_golden_case() {
    let n = 256u32;
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: n, k: n, n };
    let built = ccshape::build(&mx, &Shape { raster: 2, knob: 41966064, ..Shape::BANANADIAL }).unwrap();
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * (n * n) as u64, Box::new(|i| av(i).to_bits()));
    mem.rule(mx.b, 4 * (n * n) as u64, Box::new(|i| bv(i).to_bits()));
    mem.rule(mx.c, 4 * (n * n) as u64, Box::new(|_| 0xDEAD_BEEF));
    let code = sm70sim::words_to_code(&built.words).unwrap();
    for x in 0..built.grid[0] {
        sm70sim::run_block_with(&code, built.grid, built.block, [x, 0, 0], built.shared_bytes, &mut mem, &fma, 4_000_000_000, Options { early_copies: true, reverse: false, quantum: None }).unwrap();
    }
    let got: Vec<u32> = (0..(n * n) as u64).map(|i| mem.word(mx.c + 4 * i).unwrap()).collect();
    let want: Vec<u32> = (0..n).flat_map(|r| (0..n).map(move |c| (r, c))).map(|(r, c)| fpmatmul::element(&av, &bv, n, n, r, c, 1, &fma).to_bits()).collect();
    let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
    assert_eq!(bad, 0, "{bad} words differ from the processor's");
    if let Ok(dir) = std::env::var("GOLDEN_OUT") {
        let bytes = |v: Vec<u32>| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(format!("{dir}/golden_a_256.f32"), bytes((0..(n * n) as u64).map(|i| av(i).to_bits()).collect())).unwrap();
        std::fs::write(format!("{dir}/golden_b_256.f32"), bytes((0..(n * n) as u64).map(|i| bv(i).to_bits()).collect())).unwrap();
        std::fs::write(format!("{dir}/golden_c_256.f32"), bytes(got)).unwrap();
    }
}
