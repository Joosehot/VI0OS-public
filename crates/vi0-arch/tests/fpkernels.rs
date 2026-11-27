use vi0_arch::fpkernels::*;

#[test]
fn grid_ok() {
    assert_eq!(grid_for_matrix(4, 8, [4, 2]), Ok(([2, 2, 1], [4, 2, 1])));
}

#[test]
fn grid_not_multiple() {
    assert_eq!(grid_for_matrix(4, 8, [3, 2]), Err(Error::NotMultiple { size: 8, block_side: 3 }));
}

#[test]
fn grid_too_large() {
    assert_eq!(grid_for_matrix(64, 64, [64, 32]), Err(Error::BlockTooLarge { block: [64, 32] }));
}

#[test]
fn scale_add_block_not_pow2() {
    assert_eq!(
        scale_add(0x1000, 0x2000, 0x3000, 1.5, 64, 3),
        Err(Error::BlockNotPowerOfTwo { block_x: 3 })
    );
}

#[test]
fn matmul_zero_k() {
    let mx = Matrices { a: 0x1000, b: 0x2000, c: 0x3000, m: 4, k: 0, n: 8 };
    assert_eq!(matmul(&mx, [4, 2]), Err(Error::ZeroK));
}

#[test]
fn matmul_builds_with_14_registers() {
    let mx = Matrices { a: 0x1000, b: 0x2000, c: 0x3000, m: 4, k: 3, n: 8 };
    let k = matmul(&mx, [4, 2]).unwrap();
    assert_eq!(k.registers, 14);
    assert_eq!(k.words.len() % 4, 0);
    assert_eq!(k.listing.len() * 4, k.words.len());
}

#[test]
fn scale_add_builds() {
    let k = scale_add(0x1000, 0x2000, 0x3000, 1.5, 64, 32).unwrap();
    assert_eq!(k.words.len() % 4, 0);
    assert!(!format!("{}", Error::ZeroK).is_empty());
}
