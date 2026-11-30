use vi0_arch::bankprobe::{build, build_len, expected, expected_len, PATTERNS};
use vi0_arch::sm70sim::{self, Sparse};

#[test]
fn every_probe_stores_its_known_word() {
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    for (n, p) in PATTERNS.iter().enumerate() {
        let b = build(p, out, 3).unwrap();
        let mut m = Sparse::new();
        m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
        for t in 0..512u64 {
            assert_eq!(m.word(out + 4 * t), Some(expected(3)), "probe {n} thread {t}");
        }
        println!("PROBE {n}: {p:?}, {} instructions, {} registers", b.words.len() / 4, b.registers);
    }
}

#[test]
fn the_loop_size_probes_store_their_known_word() {
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    for per in [64u32, 256, 1024, 4096] {
        let b = build_len(&PATTERNS[0], out, 2, per).unwrap();
        let mut m = Sparse::new();
        m.rule(out, 4 * 256, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [1, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 34).unwrap();
        for t in 0..256u64 {
            assert_eq!(m.word(out + 4 * t), Some(expected_len(2, per)), "per {per} thread {t}");
        }
    }
}

#[test]
fn the_alternating_probes_alternate() {
    // Patterns 6 and 7: consecutive FFMAs read b and c from other banks (6: % 2, 7: % 4 only).
    for (n, m) in [(6usize, 2u32), (7, 4)] {
        let b = build(&PATTERNS[n], 0x5000_0000, 3).unwrap();
        let w = &b.words;
        let f: Vec<(u32, u32)> = (0..w.len() / 4).filter(|&i| w[4 * i] & 0xFFF == 0x223).map(|i| (w[4 * i + 1] & 0xFF, w[4 * i + 2] & 0xFF)).collect();
        for p in f.windows(2) {
            assert_ne!(p[0].0 % m, p[1].0 % m, "probe {n}: b");
            assert_ne!(p[0].1 % m, p[1].1 % m, "probe {n}: c");
            assert_ne!(p[1].0 % 2, p[1].1 % 2, "probe {n}: b and c in one FFMA");
        }
    }
}

#[test]
fn the_stay_probes_set_the_stay_bit_and_stay_right() {
    use vi0_arch::bankprobe::build_opts;
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    for (n, p) in PATTERNS.iter().enumerate() {
        let b = build_opts(p, out, 3, 64, true).unwrap();
        let w = &b.words;
        let ffma_stay = (0..w.len() / 4).filter(|&i| w[4 * i] & 0xFFF == 0x223).all(|i| vi0_arch::sm70sched::read(w[4 * i + 3]).yld);
        assert!(ffma_stay, "probe {n}: every FFMA has the stay bit");
        let mut m = Sparse::new();
        m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(w).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
        for t in 0..512u64 {
            assert_eq!(m.word(out + 4 * t), Some(expected(3)), "probe {n} thread {t}");
        }
    }
}

#[test]
fn the_replay_stores_its_known_word() {
    use vi0_arch::bankprobe::{build_replay, expected_replay};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let b = build_replay(out, 3, 20976).unwrap();
    assert_eq!(b.registers, 250);
    let mut m = Sparse::new();
    m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
    for t in 0..512u64 {
        assert_eq!(m.word(out + 4 * t), Some(expected_replay(3)), "thread {t}");
    }
}

#[test]
fn the_one_warp_probe_stores_its_known_word() {
    use vi0_arch::bankprobe::build_block;
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let b = build_block(&PATTERNS[0], out, 2, 64, true, 128).unwrap();
    let mut m = Sparse::new();
    m.rule(out, 4 * 256, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 8, 1], 0, &mut m, &fma, 1 << 32).unwrap();
    for t in 0..256u64 {
        assert_eq!(m.word(out + 4 * t), Some(expected_len(2, 64)), "thread {t}");
    }
}

#[test]
fn the_replay_modes_change_only_the_reuse_flags_and_stay_right() {
    use vi0_arch::bankprobe::{build_replay_mode, expected_replay};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let base = build_replay_mode(out, 3, 20976, 0).unwrap().words;
    for mode in 1..4u32 {
        let b = build_replay_mode(out, 3, 20976, mode).unwrap();
        let w = &b.words;
        for i in 0..w.len() / 4 {
            if w[4 * i] & 0xFFF == 0x223 {
                let (d0, d) = (vi0_arch::sm70sched::read(base[4 * i + 3]), vi0_arch::sm70sched::read(w[4 * i + 3]));
                assert_eq!((d0.delay, d0.yld, d0.wait_mask), (d.delay, d.yld, d.wait_mask), "mode {mode}");
                assert_eq!(d.reuse_mask, d0.reuse_mask & [3, 0, 1, 2][mode as usize], "mode {mode}");
                assert_eq!(base[4 * i..4 * i + 3], w[4 * i..4 * i + 3], "mode {mode}: the instruction itself");
            }
        }
        let mut m = Sparse::new();
        m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(w).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
        for t in 0..512u64 {
            assert_eq!(m.word(out + 4 * t), Some(expected_replay(3)), "mode {mode} thread {t}");
        }
    }
}

#[test]
fn the_replay_modes_4_to_6_stay_right_and_have_their_loads() {
    use vi0_arch::bankprobe::{build_replay_mode, expected_replay};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    for mode in 4..10u32 {
        let b = build_replay_mode(out, 3, 20976, mode).unwrap();
        let w = &b.words;
        let lds = (0..w.len() / 4).filter(|&i| w[4 * i] & 0xFFF == 0x984).count();
        println!("REPLAYMODE {mode}: {} instructions, {lds} shared loads", w.len() / 4);
        assert_eq!(lds > 0, mode >= 5, "mode {mode}");
        let mut m = Sparse::new();
        m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(w).unwrap(), [2, 1, 1], [16, 16, 1], 1024, &mut m, &fma, 1 << 32).unwrap();
        for t in 0..512u64 {
            assert_eq!(m.word(out + 4 * t), Some(expected_replay(3)), "mode {mode} thread {t}");
        }
    }
}

#[test]
fn the_data_probe_stores_the_sum_in_its_own_order() {
    use vi0_arch::bankprobe::{build_full, expected_data};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    for per in [64u32, 2048] {
        let b = build_full(&PATTERNS[0], out, 3, per, true, 256, true).unwrap();
        let mut m = Sparse::new();
        m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 34).unwrap();
        let want = expected_data(3, per, &fma);
        assert_ne!(want, 0);
        for t in 0..512u64 {
            assert_eq!(m.word(out + 4 * t), Some(want), "per {per} thread {t}");
        }
    }
}

#[test]
fn the_whole_loop_replay_stores_its_known_word() {
    // Mode 10: all 2048 FFMAs of the champion 41966064; one round = 16 steps = 16 added to each
    // accumulator = expected_replay(8).
    use vi0_arch::bankprobe::{build_replay_mode, expected_replay};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let b = build_replay_mode(out, 1, 41966064, 10).unwrap();
    assert_eq!(b.words.len() / 4 > 2048, true);
    let mut m = Sparse::new();
    m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
    for t in 0..512u64 {
        assert_eq!(m.word(out + 4 * t), Some(expected_replay(8)), "thread {t}");
    }
}

#[test]
fn the_wide_probe_stores_its_known_word() {
    use vi0_arch::bankprobe::{build_wide, expected_wide};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let b = build_wide(out, 2, 2048, true).unwrap();
    let mut m = Sparse::new();
    m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
    for t in 0..512u64 {
        assert_eq!(m.word(out + 4 * t), Some(expected_wide(2, 2048)), "thread {t}");
    }
}

#[test]
fn the_rows_probe_stores_its_known_word_and_keeps_the_bank_rule() {
    use vi0_arch::bankprobe::{build_rows, expected_wide};
    let out = 0x5000_0000u64;
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let b = build_rows(out, 2, 2048, true).unwrap();
    // Every FFMA's register-file reads (operands not reused from the FFMA before) in different % 2 banks.
    let w = &b.words;
    let mut prev: Option<(u32, u32, u8)> = None;
    let mut n = 0;
    for i in 0..w.len() / 4 {
        if w[4 * i] & 0xFFF != 0x223 { prev = None; continue; }
        let (a, bb, c) = (w[4 * i] >> 24 & 0xFF, w[4 * i + 1] & 0xFF, w[4 * i + 2] & 0xFF);
        let mut reads = alloc_reads(c);
        if !matches!(prev, Some((pa, _, m)) if pa == a && m & 1 != 0) { reads.push(a); }
        if !matches!(prev, Some((_, pb, m)) if pb == bb && m & 2 != 0) { reads.push(bb); }
        let par: std::collections::BTreeSet<u32> = reads.iter().map(|r| r % 2).collect();
        // The loop's first FFMA (after the branch) has nothing to reuse: its 3 reads are the loop's one conflict.
        if prev.is_some() { assert_eq!(par.len(), reads.len(), "FFMA {i}: reads {reads:?}"); }
        prev = Some((a, bb, vi0_arch::sm70sched::read(w[4 * i + 3]).reuse_mask));
        n += 1;
    }
    assert!(n >= 2048);
    let mut m = Sparse::new();
    m.rule(out, 4 * 512, Box::new(|_| 0xDEAD_BEEF));
    sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [2, 1, 1], [16, 16, 1], 0, &mut m, &fma, 1 << 32).unwrap();
    for t in 0..512u64 {
        assert_eq!(m.word(out + 4 * t), Some(expected_wide(2, 2048)), "thread {t}");
    }
}

fn alloc_reads(c: u32) -> Vec<u32> {
    vec![c]
}
