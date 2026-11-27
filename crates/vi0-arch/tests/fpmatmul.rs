use vi0_arch::fpbench::Sched;
use vi0_arch::fpkernels::{matmul, Matrices};
use vi0_arch::fpmatmul::*;

fn mx() -> Matrices {
    Matrices { a: 0x1000, b: 0x2000, c: 0x3000, m: 4, k: 8, n: 12 }
}

#[test]
fn operations_count() {
    assert_eq!(operations(&Matrices { a: 0, b: 0, c: 0, m: 4, k: 8, n: 12 }), 768);
}

#[test]
fn one_accumulator_serial_equals_matmul() {
    let t = Tuning { sched: Sched::Serial { delay: 15 }, accumulators: 1 };
    let k = build(&mx(), [4, 2], &t).unwrap();
    assert_eq!(k.words, matmul(&mx(), [4, 2]).unwrap().words);
    assert_eq!(k.registers, 14);
}

#[test]
fn four_accumulators_timed_registers() {
    let t = Tuning { sched: Sched::Timed, accumulators: 4 };
    assert_eq!(build(&mx(), [4, 2], &t).unwrap().registers, 23);
    let t2 = Tuning { sched: Sched::Timed, accumulators: 2 };
    assert_eq!(build(&mx(), [4, 2], &t2).unwrap().registers, 17);
}

#[test]
fn k_not_multiple() {
    let t = Tuning { sched: Sched::Timed, accumulators: 4 };
    let m = Matrices { k: 6, ..mx() };
    assert_eq!(build(&m, [4, 2], &t), Err(Error::KNotMultiple { k: 6, accumulators: 4 }));
}

#[test]
fn bad_accumulators() {
    let t = Tuning { sched: Sched::Timed, accumulators: 3 };
    assert_eq!(build(&mx(), [4, 2], &t), Err(Error::Accumulators { accumulators: 3 }));
}

#[test]
fn block_not_dividing_n() {
    let t = Tuning { sched: Sched::Timed, accumulators: 1 };
    assert_eq!(build(&mx(), [5, 2], &t), Err(Error::BlockNotDividing { m: 4, n: 12, block: [5, 2] }));
}

#[test]
fn block_not_dividing_m() {
    let t = Tuning { sched: Sched::Timed, accumulators: 1 };
    assert_eq!(build(&mx(), [4, 3], &t), Err(Error::BlockNotDividing { m: 4, n: 12, block: [4, 3] }));
}

#[test]
fn block_too_large() {
    let t = Tuning { sched: Sched::Timed, accumulators: 1 };
    let m = Matrices { m: 64, n: 64, ..mx() };
    assert_eq!(build(&m, [64, 32], &t), Err(Error::BlockTooLarge { block: [64, 32] }));
    assert!(build(&m, [32, 32], &t).is_ok());
}

#[test]
fn element_two_accumulators() {
    let v = element(&|i| i as f32, &|_| 1.0, 4, 1, 0, 0, 2, &|x, y, z| x * y + z);
    assert_eq!(v, 6.0);
}
