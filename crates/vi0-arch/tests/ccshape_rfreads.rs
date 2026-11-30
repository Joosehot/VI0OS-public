use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sched;
#[test]
fn rf_reads() {
    // For each FFMA: which of a, b come from the reuse cache (the previous instruction is an FFMA
    // that set the slot's reuse bit and read the same register in that slot), so how many of
    // a, b, c it reads from the register file, and whether two of those share a bank (reg % 2).
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    let w = ccshape::build(&mx, &Shape { knob: 20976, ..Shape::BANANADIAL }).unwrap().words;
    let n = w.len() / 4;
    let (mut f, mut three, mut two_same, mut two_diff) = (0, 0, 0, 0);
    let mut where3 = std::collections::BTreeMap::new();
    let mut prev: Option<(u32, u32, u8)> = None;
    let mut k = 0usize;
    for i in 0..n {
        if w[4 * i] & 0xFFF != 0x223 { prev = None; continue; }
        let (a, b, c) = (w[4 * i] >> 24 & 0xFF, w[4 * i + 1] & 0xFF, w[4 * i + 2] & 0xFF);
        let d = sm70sched::read(w[4 * i + 3]);
        let (ra, rb) = match prev { Some((pa, pb, m)) => (m & 1 != 0 && pa == a, m & 2 != 0 && pb == b), None => (false, false) };
        let mut rf = vec![c];
        if !ra { rf.push(a); }
        if !rb { rf.push(b); }
        f += 1;
        if rf.len() == 3 { three += 1; *where3.entry(k % 128).or_insert(0) += 1; }
        else if rf.len() == 2 { if rf[0] % 2 == rf[1] % 2 { two_same += 1 } else { two_diff += 1 } }
        prev = Some((a, b, d.reuse_mask));
        k += 1;
    }
    println!("RF {f} FFMAs: 3 register-file reads {three}; 2 reads in one bank {two_same}; 2 reads in two banks {two_diff}; 1 read {}", f - three - two_same - two_diff);
    println!("RF position in the step of the 3-read FFMAs (k % 128 -> count): {:?}", where3.iter().take(20).collect::<Vec<_>>());
}
