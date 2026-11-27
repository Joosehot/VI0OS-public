use vi0_arch::kernels::*;

fn opcodes(k: &Kernel) -> Vec<u32> {
    k.words.chunks(4).map(|c| c[0] & 0xFFF).collect()
}

#[test]
fn grid_for_cases() {
    assert_eq!(grid_for(256, 64), Ok(([4, 1, 1], [64, 1, 1])));
    assert_eq!(grid_for(100, 64), Err(Error::CountNotMultiple { count: 100, block_x: 64 }));
}

#[test]
fn add_arrays_errors() {
    assert_eq!(add_arrays(0x1000, 0x2000, 0x3000, 64, 48), Err(Error::BlockNotPowerOfTwo { block_x: 48 }));
    assert_eq!(
        add_arrays(0x1_FFFF_FFF0, 0x2000, 0x3000, 8, 8),
        Err(Error::ArrayCrosses4GiB { name: "a", address: 0x1_FFFF_FFF0, count: 8 })
    );
}

#[test]
fn add_arrays_shape() {
    let k = add_arrays(0x1000, 0x2000, 0x3000, 64, 64).unwrap();
    let ops = opcodes(&k);
    assert_eq!(k.words.len() % 4, 0);
    assert_eq!(k.listing.len(), ops.len());
    assert_eq!(*ops.last().unwrap(), 0x94D);
    for (i, &op) in ops.iter().enumerate() {
        if op == 0x986 {
            assert_eq!(ops[i - 1], 0x918, "NOP before every store");
        }
    }
    assert!(k.registers >= 3 + 2);
}

#[test]
fn loop_sum_shape() {
    let k = loop_sum(0, 0x4000).unwrap();
    let ops = opcodes(&k);
    let n = ops.len();
    assert_eq!(ops[n - 1], 0x94D);
    assert_eq!(ops[n - 2], 0x986);
    assert_eq!(ops[n - 3], 0x918);
    assert!(ops.contains(&0x947), "has a branch");
    assert_eq!(k.listing.len(), n);
}

#[test]
fn loop_sum_never_ending_is_refused() {
    assert_eq!(loop_sum(u32::MAX, 0x4000), Err(Error::LoopNeverEnds { n: u32::MAX }));
    assert!(loop_sum(u32::MAX - 1, 0x4000).is_ok());
}

#[test]
fn loop_sum_unaligned_out_is_refused() {
    assert_eq!(
        loop_sum(5, 0x4002),
        Err(Error::Unaligned { name: "out", address: 0x4002 })
    );
}
