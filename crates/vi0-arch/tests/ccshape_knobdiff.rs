use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn knobs_change_the_words() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let base = ccshape::build(&mx, &Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob: 0 }).unwrap();
    for knob in [16u32, 32, 64, 128] {
        let b = ccshape::build(&mx, &Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob }).unwrap();
        let diff = base.words.iter().zip(&b.words).filter(|(x, y)| x != y).count();
        println!("knob {knob}: {} words (base {}), {} differ in the common part, shared {} (base {}), registers {}", b.words.len(), base.words.len(), diff, b.shared_bytes, base.shared_bytes, b.registers);
        assert!(diff > 0 || b.words.len() != base.words.len());
    }
}
