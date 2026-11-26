use vi0_arch::vaspace::*;

#[test]
fn alloc_params_plain_and_external() {
    assert_eq!(alloc_params(false), vec![0u8; ALLOC_PARAMS_LEN]);
    let v = alloc_params(true);
    assert_eq!(v.len(), 48);
    assert_eq!(&v[4..8], &[8, 0, 0, 0]);
    assert!(v.iter().enumerate().all(|(i, &b)| (4..8).contains(&i) || b == 0));
}

#[test]
fn copy_pdes_one_level() {
    let l = Level { phys_address: 0x1000, size: 0x1000, aperture: 1, page_shift: 47 };
    let v = copy_pdes_params(0x2000_0000, 0x1_0000_0000, 0x1_1FFF_FFFF, &[l]).unwrap();
    assert_eq!(v.len(), COPY_PDES_LEN);
    assert_eq!(&v[0..8], &[0u8; 8]);
    assert_eq!(&v[8..16], &0x2000_0000u64.to_le_bytes());
    assert_eq!(&v[16..24], &0x1_0000_0000u64.to_le_bytes());
    assert_eq!(&v[24..32], &0x1_1FFF_FFFFu64.to_le_bytes());
    assert_eq!(&v[32..40], &[1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&v[40..48], &0x1000u64.to_le_bytes());
    assert_eq!(&v[48..56], &0x1000u64.to_le_bytes());
    assert_eq!(&v[56..60], &[1, 0, 0, 0]);
    assert_eq!(v[60], 47);
    assert!(v[61..184].iter().all(|&b| b == 0));
}

#[test]
fn copy_pdes_too_many_levels() {
    let l = Level { phys_address: 0, size: 0, aperture: 0, page_shift: 0 };
    let e = copy_pdes_params(0, 0, 0, &[l; 7]).unwrap_err();
    assert_eq!(e, Error::TooManyLevels { count: 7, max: 6 });
    let text = format!("{e}");
    assert!(text.contains('7') && text.contains('6'));
    assert!(copy_pdes_params(0, 0, 0, &[l; 6]).is_ok());
}

#[test]
fn constants_and_handle() {
    assert_eq!(handle(), 0x9000_0001);
    assert_eq!(FERMI_VASPACE_A, 0x90F1);
    assert_eq!(NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, 0x90F1_0106);
    assert_eq!(NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY, 0x0080_1813);
    assert_eq!(SPLIT_VAS_SERVER_RM_MANAGED_VA_START, 0x1_0000_0000);
    assert_eq!(SPLIT_VAS_SERVER_RM_MANAGED_VA_SIZE, 0x2000_0000);
}
