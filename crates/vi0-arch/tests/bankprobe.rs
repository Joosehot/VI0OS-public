use vi0_arch::bankprobe::{build, expected, PATTERNS};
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
