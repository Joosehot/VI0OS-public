use vi0_arch::staticinfo::*;

#[test]
fn request_is_zeroed() {
    let r = request();
    assert_eq!(r.len(), 2168);
    assert_eq!(STATIC_INFO_LEN, 2168);
    assert!(r.iter().all(|&b| b == 0));
}

#[test]
fn garbage() {
    assert_eq!(parse(&[]), Err(Error::TooShort { len: 0, need: 2168 }));
    assert_eq!(parse(&[0u8; 2167]), Err(Error::TooShort { len: 2167, need: 2168 }));
    assert_eq!(parse(&[0xFFu8; 2168]), Err(Error::TooManyRegions { count: 0xFFFF_FFFF, max: 16 }));
}

#[test]
fn zeroed_reply() {
    let i = parse(&request()).unwrap();
    assert_eq!(i, StaticInfo { internal_client: 0, internal_device: 0, internal_subdevice: 0,
        bar1_pde_base: 0, bar2_pde_base: 0, fb_regions: vec![], gpu_name: String::new() });
}

#[test]
fn one_region() {
    let mut b = request();
    b[840] = 1;
    b[856..864].copy_from_slice(&0x0FFF_FFFFu64.to_le_bytes());
    b[876] = 1;
    b[877] = 1;
    b[1820..1824].copy_from_slice(b"AD10");
    b[2152..2156].copy_from_slice(&0xC1E0_0004u32.to_le_bytes());
    let i = parse(&b).unwrap();
    assert_eq!(i.fb_regions, vec![FbRegion { base: 0, limit: 0x0FFF_FFFF, reserved: 0, performance: 0,
        compressible: true, iso: true, protected: false }]);
    assert_eq!(i.fb_regions[0].size(), 0x1000_0000);
    assert_eq!(i.gpu_name, "AD10");
    assert_eq!(i.internal_client, 0xC1E0_0004);
    let d = describe(&i);
    assert!(d.iter().any(|l| l == "fb region 0: 0x0-0xfffffff 256 MiB perf 0x0 comp 1 iso 1 prot 0: driver heap"));
}
