use vi0_arch::sm70sim::{self, Memory, Sparse};
use vi0_arch::ticketbase::{self, Product, WordRule};
use vi0_arch::ticketmv8::*;

const RULE: WordRule = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };

#[test]
fn cases() {
    assert_eq!(row_words(64), Ok(16));
    assert_eq!(row_words(20), Err(Error::NotMultiple { n: 20 }));
    let bag = [0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C];
    for p in 0..16 { assert_eq!(ticket(&bag, p), p as u8); }
    assert_eq!(bag_instructions(), 74);
    assert_eq!(bytes_moved(8, 64), 512);
    let p = Product { w: 0x1000, x: 0x8000, y: 0x9000, m: 8, n: 64 };
    let b = build(&p, &[0.0; 256], 4, 1).unwrap();
    assert_eq!(b.kernel.registers, 42);
    assert_eq!(b.shared_bytes, 1024);
    assert_eq!(build(&p, &[0.0; 255], 4, 1), Err(Error::Codebook { needed: 256, given: 255 }));
    assert_eq!(build(&p, &[0.0; 256], 4, 3), Err(Error::Accumulators { accumulators: 3 }));
}

#[test]
fn runs_in_simulator() {
    let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
    let cb: Vec<f32> = (0..256).map(|i| i as f32 * 0.37 - 20.0).collect();
    let x: Vec<f32> = (0..64).map(|j| (j as f32 * 1.7 - 31.0) / 7.0).collect();
    let p = Product { w: 0x10_0000, x: 0x20_0000, y: 0x30_0000, m: 8, n: 64 };
    for acc in [1u8, 2, 4] {
        let built = build(&p, &cb, 4, acc).unwrap();
        let code = sm70sim::words_to_code(&built.kernel.words).unwrap();
        let mut mem = Sparse::new();
        mem.rule(p.w, 8 * 64, Box::new(|i| ticketbase::word(&RULE, i)));
        let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
        mem.fill(p.x, &xb);
        mem.fill(p.y, &[0xDEAD_BEEF; 8]);
        let (g, b) = ticketbase::grid(8, 4).unwrap();
        sm70sim::run_grid(&code, g, b, built.shared_bytes, &mut mem, &fma, 10_000_000).unwrap();
        for r in 0..8u64 {
            let words: Vec<u32> = (0..16).map(|i| ticketbase::word(&RULE, r * 16 + i)).collect();
            let want = row_sum(&words, 64, &cb, &x, acc, &fma).unwrap();
            assert_eq!(mem.load(p.y + 4 * r).unwrap(), want.to_bits(), "row {r} acc {acc}");
        }
    }
}
