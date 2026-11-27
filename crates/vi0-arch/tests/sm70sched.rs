use vi0_arch::sm70sched::*;

fn d(delay: u8, wr: Option<u8>, rd: Option<u8>, wait: u8) -> Deps {
    Deps { delay, yld: false, wr_bar: wr, rd_bar: rd, wait_mask: wait, reuse_mask: 0 }
}

#[test]
fn word_no_barriers() {
    // delay 15 << 9 = 0x1E00 | yld 0 << 13 | wr 7 << 14 = 0x1C000 | rd 7 << 17 = 0xE0000
    assert_eq!(word(&d(15, None, None, 0)), Ok(0x000F_DE00));
}

#[test]
fn sm70_constant_has_yield() {
    // crate::sm70's 0x000FFE00 = the word above | bit 13 (yield)
    let x = Deps { yld: true, ..d(15, None, None, 0) };
    assert_eq!(word(&x), Ok(0x000F_FE00));
    assert_eq!(read(0x000F_FE00), x);
}

#[test]
fn word_with_barriers() {
    // delay 15 << 9 = 0x1E00 | wr 0 << 14 | rd 1 << 17 = 0x20000
    assert_eq!(word(&d(15, Some(0), Some(1), 0)), Ok(0x0002_1E00));
}

#[test]
fn delay_out_of_range() {
    assert_eq!(word(&d(16, None, None, 0)), Err(Error::Delay { delay: 16 }));
}

#[test]
fn read_reverses_word() {
    let x = d(15, Some(0), Some(1), 3);
    assert_eq!(read(word(&x).unwrap()), x);
}

#[test]
fn serial_rule() {
    let got = serial(&[Kind::Fixed, Kind::Nop, Kind::Store, Kind::Exit]);
    assert_eq!(
        got,
        vec![d(15, Some(0), Some(1), 0), d(15, None, None, 3), d(15, None, Some(1), 3), d(15, None, None, 0x3f)]
    );
}

#[test]
fn apply_keeps_other_bits() {
    // bits 0..9 (0x123) and 30..32 (0xC000_0000) stay; scheduling bits become 0x000FDE00
    let mut i = [0, 0, 0, 0xC000_0123];
    apply(&mut i, &d(15, None, None, 0)).unwrap();
    assert_eq!(i[3], 0xC00F_DF23);
}
