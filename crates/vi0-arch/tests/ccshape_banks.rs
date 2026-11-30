use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sched;
#[test]
fn bank_count() {
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    for knob in [240u32, 240 | 512, 240 | 2048, 240 | 2048 | 512, 240 | 256, 240 | 256 | 512, 240 | 1024, 240 | 256 | 512 | 1024 | 2048] {
        let b = ccshape::build(&mx, &Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob }).unwrap();
        let w = &b.words;
        let n = w.len() / 4;
        let (mut ffma, mut c2, mut c3) = (0, 0, 0);
        let mut prev_reuse = 0u8;
        for i in 0..n {
            let op = w[4 * i] & 0xFFF;
            let d = sm70sched::read(w[4 * i + 3]);
            if op == 0x223 {
                ffma += 1;
                let a = w[4 * i] >> 24 & 0xFF;
                let bb = w[4 * i + 1] & 0xFF;
                let c = w[4 * i + 2] & 0xFF;
                // Operands read from the register file: not the ones the previous FFMA kept in its reuse slots.
                let mut rf = Vec::new();
                if prev_reuse & 1 == 0 { rf.push(a); }
                if prev_reuse & 2 == 0 { rf.push(bb); }
                rf.push(c);
                let same2 = (0..rf.len()).any(|x| (x + 1..rf.len()).any(|y| rf[x] % 2 == rf[y] % 2));
                if same2 { c2 += 1; }
                if rf.len() == 3 && rf[0] % 2 == rf[1] % 2 && rf[1] % 2 == rf[2] % 2 { c3 += 1; }
                prev_reuse = d.reuse_mask;
            } else if !(op == 0x984 && knob & 512 != 0) { prev_reuse = 0; }
        }
        let p = ccshape::plan(&Shape { bm: 128, bn: 256, bk: 8, tm: 8, tn: 16, wr: 2, wc: 16, raster: 8, knob }).unwrap(); println!("knob {knob}: g {} registers {} code {} words; {ffma} FFMAs in the code; register-file reads in the same bank (reg % 2): {c2} with 2 or more, {c3} with 3", p.g, p.registers, w.len());
    }
}
