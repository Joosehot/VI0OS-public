use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn hash() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for knob in [0u32, 96, 240] {
        let w = ccshape::build(&mx, &Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob }).unwrap().words;
        let h = w.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
        println!("HASH knob {knob}: {} words {h:016x}", w.len());
    }
}
