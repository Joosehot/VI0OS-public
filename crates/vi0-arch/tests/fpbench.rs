// These build errors are not in fpbench: src/sm70timed.rs (task 1) imports `vec`, `Vec` and
// `Kind` twice (E0252). Only sm70timed's owner can fix that.
use vi0_arch::fpbench::*;

fn shape(chains: u8, per_round: u32, rounds: u32, out: u64) -> Shape {
    Shape { chains, per_round, rounds, mul: 1.0, add: [0.0; 8], out }
}

#[test]
fn smallest_kernel_has_13_instructions() {
    let k = build(&shape(1, 1, 1, 0x1000), Sched::Timed).unwrap();
    assert_eq!(k.words.len(), 52);
}

#[test]
fn eight_chains_register_count() {
    let k = build(&shape(8, 64, 10, 0x1000), Sched::Serial { delay: 15 }).unwrap();
    assert_eq!(k.registers, 22);
}

#[test]
fn per_round_not_multiple_of_chains() {
    assert_eq!(
        build(&shape(3, 4, 1, 0), Sched::Timed),
        Err(Error::PerRound { per_round: 4, chains: 3 })
    );
}

#[test]
fn steps_and_operations() {
    let s = shape(4, 64, 100, 0);
    assert_eq!(chain_result_steps(&s), 1600);
    assert_eq!(operations(&s, 65536), 838860800);
}

#[test]
fn words_differ_only_in_word_3() {
    let s = shape(2, 8, 3, 0x2000);
    let a = build(&s, Sched::Timed).unwrap();
    let b = build(&s, Sched::Serial { delay: 15 }).unwrap();
    assert_eq!(a.words.len(), b.words.len());
    for (i, (x, y)) in a.words.iter().zip(b.words.iter()).enumerate() {
        if i % 4 != 3 {
            assert_eq!(x, y, "word {i}");
        }
    }
}

#[test]
fn serial_delay_must_be_1_to_15() {
    let s = shape(1, 1, 1, 0x1000);
    assert_eq!(build(&s, Sched::Serial { delay: 0 }), Err(Error::Delay { delay: 0 }));
    assert_eq!(build(&s, Sched::Serial { delay: 16 }), Err(Error::Delay { delay: 16 }));
    assert!(build(&s, Sched::Serial { delay: 1 }).is_ok());
}
