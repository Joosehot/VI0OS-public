use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
#[test]
fn b_c_parity() {
    // The bank probes' rule (2026-11-30): an FFMA whose b and c registers have the same parity
    // stalls dispatch (2.56 against 0.71 a issue). Count them in the champion's code.
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for knob in [20976u32, 20976 | 512, 152048] {
        let w = ccshape::build(&mx, &Shape { knob, ..Shape::BANANADIAL }).unwrap().words;
        let (mut f, mut same) = (0, 0);
        for i in 0..w.len() / 4 {
            if w[4 * i] & 0xFFF == 0x223 {
                f += 1;
                if (w[4 * i + 1] & 0xFF) % 2 == (w[4 * i + 2] & 0xFF) % 2 { same += 1; }
            }
        }
        println!("BC knob {knob}: {same} of {f} FFMAs with b and c of the same parity");
    }
}
