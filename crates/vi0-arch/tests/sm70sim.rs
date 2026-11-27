use vi0_arch::sm70sim::*;

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[test]
fn unmapped_load() {
    assert_eq!(Sparse::new().load(0x1000), Err(Error::Unmapped { address: 0x1000 }));
}

#[test]
fn words_to_code_cases() {
    assert_eq!(words_to_code(&[1, 2, 3]), Err(Error::Code { words: 3 }));
    assert_eq!(words_to_code(&[1, 2, 3, 4]), Ok(vec![[1, 2, 3, 4]]));
}

#[test]
fn unknown_opcode() {
    let mut m = Sparse::new();
    let r = run_block(&[[0, 0, 0, 0]], [1, 1, 1], [1, 1, 1], [0, 0, 0], 0, &mut m, &fma, 100);
    assert_eq!(r, Err(Error::Unknown { index: 0, opcode: 0 }));
}

#[test]
fn loop_sum_runs() {
    let k = vi0_arch::kernels::loop_sum(10, 0x1000).unwrap();
    let code = words_to_code(&k.words).unwrap();
    let mut m = Sparse::new();
    let s = run_grid(&code, [1, 1, 1], [1, 1, 1], 0, &mut m, &fma, 10000);
    assert!(s.is_ok(), "{:?}", s);
    assert_eq!(m.word(0x1000), Some(55));
}

#[test]
fn loop_over_limit() {
    let k = vi0_arch::kernels::loop_sum(1000, 0x1000).unwrap();
    let code = words_to_code(&k.words).unwrap();
    let mut m = Sparse::new();
    let r = run_grid(&code, [1, 1, 1], [1, 1, 1], 0, &mut m, &fma, 50);
    assert_eq!(r, Err(Error::Limit { limit: 50 }));
}
