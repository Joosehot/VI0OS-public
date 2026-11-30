use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn loop_size() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for (bk, knob) in [(8u32, 240u32), (16, 240), (16, 20976)] {
        let w = ccshape::build(&mx, &Shape { bk, knob, ..Shape::BANANADIAL }).unwrap().words;
        let n = w.len() / 4;
        // The loop: from the branch's target to the backward branch (opcode 0x947 with a negative offset).
        let back = (0..n).filter(|&i| w[4 * i] & 0xFFF == 0x947 && (w[4 * i + 1] as i32) < 0).last().unwrap();
        let off = w[4 * back + 1] as i32; // bytes (bra puts offset_bytes / 4 << 2)
        let top = (back as i64 + 1 + off as i64 / 16) as usize;
        println!("SIZE bk {bk} knob {knob}: {n} instructions in all, the loop {} instructions = {} bytes", back + 1 - top, 16 * (back + 1 - top));
    }
}
