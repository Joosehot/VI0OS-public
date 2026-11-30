use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn clock_knobs_change_only_their_words() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let base = ccshape::build(&mx, &Shape::BANANADIAL).unwrap().words;
    for extra in [4096u32, 8192, 16384] {
        let w = ccshape::build(&mx, &Shape { knob: Shape::BANANADIAL.knob | extra, ..Shape::BANANADIAL }).unwrap().words;
        let d: Vec<usize> = (0..base.len() / 4).filter(|&i| base[4 * i..4 * i + 4] != w[4 * i..4 * i + 4]).collect();
        println!("CLOCK knob +{extra}: {} instructions differ, opcodes {:?}", d.len(), d.iter().map(|&i| format!("{:#x}", w[4 * i] & 0xFFF)).collect::<std::collections::BTreeSet<_>>());
        assert_eq!(base.len(), w.len());
    }
}
