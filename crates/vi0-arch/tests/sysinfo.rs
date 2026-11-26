use vi0_arch::sysinfo::*;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

#[test]
fn system_info_size_and_fields() {
    let info = system_info(&Machine::default());
    assert_eq!(info.len(), SYSTEM_INFO_LEN);
    assert_eq!(info.len(), 664);
    let m = Machine { bar0: 0xF000_0000, ..Default::default() };
    let info = system_info(&m);
    assert_eq!(&info[0..8], &0xF000_0000u64.to_le_bytes());
    assert_eq!(&info[64..72], &[0, 0x80, 8, 0, 0, 0x10, 0, 0]);
    assert_eq!(&info[MAX_USER_VA..MAX_USER_VA + 8], &USER_VA_LIMIT.to_le_bytes());
    assert!(info[ACPI_METHOD_DATA..ACPI_METHOD_DATA + ACPI_METHOD_DATA_LEN].iter().all(|b| *b == 0));
}

#[test]
fn bus_device_func_packs() {
    let m = Machine { bus: 1, slot: 0, function: 0, ..Default::default() };
    assert_eq!(bus_device_func(&m), 0x100);
}

#[test]
fn registry_one_entry() {
    assert_eq!(
        registry(&[("A", 5)]),
        vec![26, 0, 0, 0, 1, 0, 0, 0, 24, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, 4, 0, 0, 0, b'A', 0]
    );
}

#[test]
fn registry_default() {
    let r = registry(DEFAULT_REGISTRY);
    assert_eq!(r.len(), 117);
    assert_eq!(u32_at(&r, 0), 117);
    assert_eq!(u32_at(&r, 4), 3);
    assert_eq!(u32_at(&r, 8), 56);
    assert_eq!(u32_at(&r, 8 + REGISTRY_ENTRY_LEN), 76);
    assert_eq!(u32_at(&r, 8 + 2 * REGISTRY_ENTRY_LEN), 98);
    assert_eq!(&r[56..76], b"RMSecBusResetEnable\0");
    assert_eq!(&r[98..117], b"RMDevidCheckIgnore\0");
}
