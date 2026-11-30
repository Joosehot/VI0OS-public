use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn words() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let w = ccshape::build(&mx, &Shape { knob: 414192, ..Shape::BANANADIAL }).unwrap().words;
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..w.len() / 4 {
        let op = w[4 * i] & 0xFFF;
        if [0x9b0, 0xf8c, 0x388].contains(&op) || (op == 0x984 && w[4 * i] >> 24 == 0xff) {
            let key = format!("{op:#05x}: {:08x}{:08x} / {:08x}{:08x}", w[4 * i + 1], w[4 * i], w[4 * i + 3], w[4 * i + 2]);
            if seen.insert(format!("{op:#05x}{:08x}", w[4 * i] & 0xFFFF_0FFF)) { println!("WORDS {key}"); }
        }
    }
}
