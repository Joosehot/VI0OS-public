use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sched;
#[test]
fn dump_reuse() {
    let sh = Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob: 0 };
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let b = ccshape::build(&mx, &sh).unwrap();
    let w = &b.words;
    let n = w.len() / 4;
    let top = (0..n).find(|&i| w[4 * i] & 0xFFF == 0x91a).unwrap();
    let mut step = -1i32;
    let mut line = String::new();
    for i in top..n {
        let op = w[4 * i] & 0xFFF;
        let d = sm70sched::read(w[4 * i + 3]);
        if op == 0x223 {
            if d.wait_mask != 0 { if !line.is_empty() { println!("{line}"); } step += 1; line = format!("step {step}:"); }
            let breg = w[4 * i + 1] & 0xFF;
            let areg = w[4 * i] >> 24 & 0xFF;
            line += &format!(" a{areg}b{breg}{}", match d.reuse_mask { 1 => "A", 2 => "B", 3 => "AB", _ => "" });
        } else if op == 0x984 { line += &format!(" [LDS r{} sb{:?}]", w[4 * i] >> 16 & 0xFF, d.wr_bar); }
        else if op == 0x947 { break; }
        else { line += &format!(" [{op:#x}]"); }
    }
    println!("{line}");
}
