use vi0_arch::rmalloc::*;

#[test]
fn alloc_layout() {
    let b = alloc(1, 2, 3, 0x80, &[9, 9]);
    assert_eq!(b.len(), 34);
    assert_eq!(ALLOC_HEADER_LEN, 32);
    assert_eq!(&b[0..4], &[1, 0, 0, 0]);
    assert_eq!(&b[4..8], &[2, 0, 0, 0]);
    assert_eq!(&b[8..12], &[3, 0, 0, 0]);
    assert_eq!(&b[12..16], &[0x80, 0, 0, 0]);
    assert_eq!(&b[16..20], &[0, 0, 0, 0]);
    assert_eq!(&b[20..24], &[2, 0, 0, 0]);
    assert_eq!(&b[24..32], &[0; 8]);
    assert_eq!(&b[32..], &[9, 9]);
}

#[test]
fn alloc_roundtrip_and_garbage() {
    let b = alloc(1, 2, 3, 0x80, &[9, 9]);
    assert_eq!(alloc_reply(&b), Ok(AllocReply { status: 0, object: 3, params: &[9, 9] }));
    assert_eq!(alloc_reply(&[]), Err(Error::TooShort { len: 0, need: 32 }));
    assert_eq!(
        alloc_reply(&[0xFF; 40]),
        Err(Error::Status { status: 0xFFFF_FFFF, class: 0xFFFF_FFFF, object: 0xFFFF_FFFF })
    );
    let _ = alloc_reply(&b[..33]);
}

#[test]
fn free_layout() {
    assert_eq!(FREE_LEN, 16);
    assert_eq!(
        free(0xc1d00000, 0, 0xcaf00000),
        vec![0, 0, 0xd0, 0xc1, 0, 0, 0, 0, 0, 0, 0xf0, 0xca, 0, 0, 0, 0]
    );
    assert_eq!(free_reply(&free(1, 0, 3)), Ok(()));
    assert!(free_reply(&[]).is_err());
    assert!(free_reply(&[0xFF; 16]).is_err());
}

#[test]
fn free_parent_is_always_zero() {
    let b = free(0xc1d00000, 0xde700000, 0xcaf00000);
    assert_eq!(b.len(), FREE_LEN);
    assert_eq!(&b[0..4], &0xc1d00000u32.to_le_bytes());
    assert_eq!(&b[4..8], &[0, 0, 0, 0]);
    assert_eq!(&b[8..12], &0xcaf00000u32.to_le_bytes());
    assert_eq!(&b[12..16], &[0, 0, 0, 0]);
    assert_eq!(b, free(0xc1d00000, 0, 0xcaf00000));
}

#[test]
fn names() {
    assert_eq!(status_name(0), "NV_OK");
    assert_eq!(status_name(0x51), "NV_ERR_NO_MEMORY");
    assert_eq!(status_name(0x1234), "unknown");
}
