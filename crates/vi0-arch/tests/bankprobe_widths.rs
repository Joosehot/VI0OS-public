#[test]
fn mode7_widths() {
    for mode in [7u32, 8, 9] {
    let w = vi0_arch::bankprobe::build_replay_mode(0x5000_0000, 3, 20976, mode).unwrap().words;
    let mut h = std::collections::BTreeMap::new();
    for i in 0..w.len() / 4 {
        if w[4 * i] & 0xFFF == 0x984 { *h.entry(w[4 * i + 2] >> 9 & 7).or_insert(0) += 1; }
    }
    println!("WIDTHS mode {mode} loads by mem type (5 = 64-bit, 6 = 128-bit): {h:?}");
    }
}
