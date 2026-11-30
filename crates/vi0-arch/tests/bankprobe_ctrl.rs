use vi0_arch::bankprobe::{build, PATTERNS};
use vi0_arch::sm70sched;
#[test]
fn probe_ctrl() {
    let w = build(&PATTERNS[0], 0x5000_0000, 1024).unwrap().words;
    let mut hist = std::collections::BTreeMap::new();
    for i in 0..w.len() / 4 {
        if w[4 * i] & 0xFFF == 0x223 {
            let d = sm70sched::read(w[4 * i + 3]);
            *hist.entry((d.delay, d.yld, d.reuse_mask)).or_insert(0) += 1;
        }
    }
    println!("PCTRL probe 0 FFMA (delay, yld, reuse) -> count: {hist:?}");
}
