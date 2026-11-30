use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn count() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for knob in [20976u32, 152048, 414192, 23024, 152048 | 2048] {
        let w = ccshape::build(&mx, &Shape { knob, ..Shape::BANANADIAL }).unwrap().words;
        println!("COUNT knob {knob}: {} instructions", w.len() / 4);
    }
}
