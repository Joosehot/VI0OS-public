use vi0_arch::dispatch::*;

#[test]
fn init_for_ada() {
    // SET_OBJECT: INC(1)<<29 | count 1<<16 | subc 1<<13 | 0x0000>>2 = 0x20012000
    // SHARED_WINDOW_A: 1<<29 | 2<<16 | 1<<13 | 0x02a0>>2 (0xa8) = 0x200220A8
    // LOCAL_WINDOW_A:  1<<29 | 2<<16 | 1<<13 | 0x07b0>>2 (0x1ec) = 0x200221EC
    assert_eq!(
        init_words(0xC9C0),
        Ok(vec![0x20012000, 0xC9C0, 0x200220A8, 0x0, 0xFE000000, 0x200221EC, 0x0, 0xFF000000])
    );
}

#[test]
fn init_rejects_old_class() {
    assert_eq!(init_words(0xC5C0), Err(Error::Class { class: 0xC5C0 }));
}

#[test]
fn launch_ok() {
    // SEND_PCAS_A: 1<<29 | 1<<16 | 1<<13 | 0x02b4>>2 (0xad) = 0x200120AD, value addr>>8
    // PCAS2_B immd: 4<<29 | 3<<16 | 1<<13 | 0x02c0>>2 (0xb0) = 0x800320B0
    assert_eq!(launch_words(0x1_2345_6700), Ok(vec![0x200120AD, 0x01234567, 0x800320B0]));
}

#[test]
fn launch_errors() {
    assert_eq!(launch_words(0x1_2345_6780), Err(Error::Unaligned { address: 0x1_2345_6780 }));
    assert_eq!(launch_words(1 << 40), Err(Error::Address { address: 1 << 40 }));
}

#[test]
fn constants_and_describe() {
    assert_eq!(SUBCHANNEL_COMPUTE, 1);
    assert_eq!(QMD_ALIGN, 0x100);
    let lines = describe(&launch_words(0x100).unwrap());
    assert!(!lines.is_empty());
    assert!(lines.iter().any(|l| l.contains("02b4") || l.contains("2b4")));
}
