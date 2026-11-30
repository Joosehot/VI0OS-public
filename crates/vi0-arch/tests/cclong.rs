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
