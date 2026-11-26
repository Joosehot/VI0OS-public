use vi0_arch::chanmem::*;

#[test]
fn join_words() {
    assert_eq!(
        join(0x1_2345_6000, 1 << 47),
        vec![(0x200, 0x2345_6C00), (0x204, 0x1), (0x208, 0xFFFF_FFFF), (0x20c, 0x7FFF)]
    );
    assert_eq!(
        join(0x20_0000, 0),
        vec![(0x200, 0x20_0C00), (0x204, 0), (0x208, 0xFFFF_FFFF), (0x20c, 0xFFFF_FFFF)]
    );
}

#[test]
fn userd() {
    assert_eq!(userd_address(0x10_0000, 11), 0x10_0600);
    assert_eq!(userd_address(0x10_0000, 8), 0x10_0000);
    assert_eq!(USERD_GP_GET, 0x88);
    assert_eq!(USERD_GP_PUT, 0x8c);
    assert_eq!(USERD_BYTES, 0x200);
    assert_eq!(INSTANCE_BYTES, 0x1000);
    assert_eq!(CHID_PER_USERD, 8);
    assert!(USERD_CLEARED.iter().all(|&o| o < USERD_BYTES));
}

#[test]
fn entries() {
    assert_eq!(
        gpfifo_entry(0x12_3456_7000, 0x10),
        Some([0x00, 0x70, 0x56, 0x34, 0x12, 0x40, 0x00, 0x00])
    );
    assert_eq!(gpfifo_entry(0x1003, 0), None);
    assert_eq!(gpfifo_entry(u64::MAX, u32::MAX), None);
}
