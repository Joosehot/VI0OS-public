//! The INT2/4 master's code words (tcgemm --v 2 --swizzle --stages 4 --spread --prefetch --midbar
//! --raster 16 --serpentine --imma-delay 8 --s4) at fixed addresses, as a hash: a refactor that
//! leaves every new knob off must not change them.
use vi0_arch::exacttc::{gemm2, Opt2};

#[test]
fn master_words_hash() {
    let o = Opt2 { swizzle: true, stages: 4, spread: true, prefetch: true, midbar: true, raster: 16, serpentine: true, imma_delay: 8, s4: true, ..Default::default() };
    let g = gemm2(0x7_0000_0000, 0x7_4000_0000, 0x7_8000_0000, 8192, 8192, 4096, o).unwrap();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in &g.words {
        h = (h ^ *w as u64).wrapping_mul(0x100_0000_01b3);
    }
    println!("master words {} hash {h:016x}", g.words.len());
    assert_eq!((g.words.len(), h), (4832, 0x3f6f_418d_f84e_3550), "the master's code changed");
}
