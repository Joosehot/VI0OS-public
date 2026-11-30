use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn depth4_loop_size() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for (bk, knob) in [(4u32, 20976u32), (4, 240), (8, 20976), (16, 20976)] {
        match ccshape::build(&mx, &Shape { bk, knob, ..Shape::BANANADIAL }) {
            Ok(b) => {
                let w = &b.words;
                let n = w.len() / 4;
                let back = (0..n).filter(|&i| w[4 * i] & 0xFFF == 0x947 && (w[4 * i + 1] as i32) < 0).map(|i| (i, (i as i64 + 1 + (w[4 * i + 1] as i32) as i64 / 16) as usize)).map(|(i, t)| i + 1 - t).max().unwrap();
                println!("D4 depth {bk} knob {knob}: registers {}, shared {}, loop {back} instructions = {} bytes", b.registers, b.shared_bytes, 16 * back);
            }
            Err(e) => println!("D4 depth {bk} knob {knob}: {e}"),
        }
    }
}
