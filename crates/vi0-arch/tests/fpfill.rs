use vi0_arch::fpbench::Sched;
use vi0_arch::fpfill::*;
use vi0_arch::sm70sched::SERIAL_DELAY;

const R: Rule = Rule { first: 0x3f80_0000, step: 1, wrap: 4 };

#[test]
fn value_matches_loop() {
    assert_eq!(value(&R, 5), 0x3f80_0001);
    for i in 0..20u64 {
        assert_eq!(value(&R, i), 0x3f80_0000u32.wrapping_add((i % 4) as u32));
    }
}

#[test]
fn check_rules() {
    assert_eq!(check_rule(&Rule { first: 0x3f80_0000, step: 1, wrap: 3 }), Err(Error::Wrap { wrap: 3 }));
    assert_eq!(check_rule(&R), Ok(()));
    assert!(check_rule(&Rule { first: 0, step: 1, wrap: 4 }).is_err());
    assert!(check_rule(&Rule { first: 0x3fff_ffff, step: 1, wrap: 4 }).is_err());
}

#[test]
fn runs_cover_once() {
    assert_eq!(runs(10, &R), vec![(0, 4), (4, 4), (8, 2)]);
    let r = runs(1000, &R);
    let mut next = 0u64;
    for (s, c) in r {
        assert_eq!(s, next);
        assert_eq!(s % 4, 0);
        assert!(c >= 1 && c <= 4);
        next += c as u64;
    }
    assert_eq!(next, 1000);
}

#[test]
fn grid_and_fill() {
    assert_eq!(grid_for_fill(256, 64), Ok(([4, 1, 1], [64, 1, 1])));
    assert!(grid_for_fill(100, 64).is_err());
    assert_eq!(fill(0x1000, 0, &R, 1, Sched::Timed), Err(Error::Empty));
    for s in [Sched::Timed, Sched::Serial { delay: 15 }] {
        let k = fill(0x1000, 4, &R, 2, s).unwrap();
        assert_eq!(k.registers, REGISTERS);
        assert_eq!(k.words.len(), 11 * 4);
    }
}

#[test]
fn serial_delay_below_serial_delay_refused() {
    for delay in [1u8, SERIAL_DELAY - 1] {
        assert_eq!(fill(0x1000, 4, &R, 2, Sched::Serial { delay }), Err(Error::Delay { delay }));
    }
    assert_eq!(fill(0x1000, 4, &R, 2, Sched::Serial { delay: 16 }), Err(Error::Delay { delay: 16 }));
    assert!(fill(0x1000, 4, &R, 2, Sched::Serial { delay: SERIAL_DELAY }).is_ok());
}
