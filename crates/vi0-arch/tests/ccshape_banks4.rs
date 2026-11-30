use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sched;
#[test]
fn bank4_count() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for knob in [20976u32, 20976 | 512] {
        let w = ccshape::build(&mx, &Shape { knob, ..Shape::BANANADIAL }).unwrap().words;
        let n = w.len() / 4;
        let (mut f, mut m2, mut m4) = (0, 0, 0);
        let mut prev = 0u8;
        for i in 0..n {
            let op = w[4 * i] & 0xFFF;
            let d = sm70sched::read(w[4 * i + 3]);
            if op == 0x223 {
                f += 1;
                let (a, b, c) = (w[4 * i] >> 24 & 0xFF, w[4 * i + 1] & 0xFF, w[4 * i + 2] & 0xFF);
                let mut rf = Vec::new();
                if prev & 1 == 0 { rf.push(a); }
                if prev & 2 == 0 { rf.push(b); }
                rf.push(c);
                let clash = |m: u32| (0..rf.len()).any(|x| (x + 1..rf.len()).any(|y| rf[x] % m == rf[y] % m));
                if clash(2) { m2 += 1; }
                if clash(4) { m4 += 1; }
                prev = d.reuse_mask;
            } else if !(op == 0x984 && knob & 512 != 0) { prev = 0; }
        }
        println!("BANKS knob {knob}: {f} FFMAs; register-file reads clashing by reg % 2: {m2}, by reg % 4: {m4}");
    }
}
