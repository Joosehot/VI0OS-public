use vi0_arch::fpkernels::Matrices;
use vi0_arch::lightmm::*;
use vi0_arch::tilemm::Tile;

fn card() -> Config { Config { tile: Tile { rows: 8, cols: 8 }, workers: [8, 8], fetchers: 32, depth: 16, queue: Some(0x2000_0000), wide: false } }
fn small() -> Config { Config { tile: Tile { rows: 2, cols: 4 }, workers: [2, 2], fetchers: 2, depth: 8, queue: None, wide: false } }
fn val(s: u64, i: u64) -> f32 { let h = (i.wrapping_mul(2654435761).wrapping_add(s)) % 1021; (h as f32 - 510.0) / 256.0 }

#[test]
fn card_shape() {
    assert_eq!(block_threads(&card()), 96);
    assert_eq!(shared_bytes(&card()), 16400);
    let mx = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };
    assert_eq!(items(&mx, &card()), Ok(16384));
    let b = build(&mx, &card()).unwrap();
    assert_eq!(b.barriers, 1);
    assert_eq!(b.words[b.words.len() - 4] & 0xFFF, 0x94D);
}

#[test]
fn small_counts_and_refusal() {
    let mx = Matrices { a: 0, b: 0x1000, c: 0x2000, m: 8, k: 16, n: 16 };
    assert_eq!(items(&mx, &small()), Ok(4));
    assert_eq!(worker_step_instructions(&small()), 19);
    assert_eq!(fetch_instructions(&small()), 108);
    assert_eq!(build(&mx, &Config { depth: 5, ..small() }), Err(Error::Depth { depth: 5 }));
    assert_eq!(operations(&mx), 4096);
}

#[test]
fn small_matches_processor() {
    use vi0_arch::sm70sim::*;
    let mx = Matrices { a: 0x1_0000, b: 0x2_0000, c: 0x3_0000, m: 8, k: 16, n: 16 };
    let cfg = small();
    let built = build(&mx, &cfg).unwrap();
    let mut mem = Sparse::new();
    mem.rule(mx.a, 4 * 8 * 16, Box::new(|i| val(1, i).to_bits()));
    mem.rule(mx.b, 4 * 16 * 16, Box::new(|i| val(7, i).to_bits()));
    mem.fill(mx.c, &vec![0xDEAD_BEEF; 8 * 16]);
    let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
    let (g, bl) = grid(&mx, &cfg, 1).unwrap();
    run_grid(&words_to_code(&built.words).unwrap(), g, bl, built.shared_bytes, &mut mem, &fma, 10_000_000).unwrap();
    for r in 0..8 { for c in 0..16 {
        let e = vi0_arch::fpmatmul::element(&|i| val(1, i), &|i| val(7, i), 16, 16, r, c, 1, &fma);
        assert_eq!(mem.word(mx.c + 4 * (r as u64 * 16 + c as u64)), Some(e.to_bits()), "C[{r}][{c}]");
    } }
}
