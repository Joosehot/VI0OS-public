use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn half_size() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for knob in [20976u32, 20976 | 32768, 21488 | 32768] {
        let b = ccshape::build(&mx, &Shape { knob, ..Shape::BANANADIAL }).unwrap();
        let w = &b.words;
        let n = w.len() / 4;
        let ffma = (0..n).filter(|&i| w[4 * i] & 0xFFF == 0x223).count();
        let back = (0..n).filter(|&i| w[4 * i] & 0xFFF == 0x947 && (w[4 * i + 1] as i32) < 0).map(|i| (i, (i as i64 + 1 + (w[4 * i + 1] as i32) as i64 / 16) as usize)).collect::<Vec<_>>();
        let outer = back.iter().map(|&(i, t)| i + 1 - t).max().unwrap();
        println!("HALF knob {knob}: {n} instructions, {ffma} FFMAs in the code, registers {}, the outer loop {outer} instructions = {} bytes", b.registers, 16 * outer);
    }
}
