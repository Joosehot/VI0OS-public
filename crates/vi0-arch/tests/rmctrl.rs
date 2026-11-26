use vi0_arch::rmctrl::*;

#[test]
fn request_layout() {
    let b = control(0xC1D0_0001, 0xBEEF_0003, 0x2080_0A2A, &[9, 8]);
    assert_eq!(CTRL_HEADER_LEN, 24);
    assert_eq!(
        b,
        vec![1, 0, 0xD0, 0xC1, 3, 0, 0xEF, 0xBE, 0x2A, 0x0A, 0x80, 0x20, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 9, 8]
    );
}

#[test]
fn round_trip() {
    let b = control(1, 2, 0x10, &[7, 7, 7]);
    assert_eq!(control_reply(&b), Ok(ControlReply { status: 0, cmd: 0x10, params: &[7, 7, 7] }));
}

#[test]
fn garbage() {
    assert_eq!(control_reply(&[]), Err(Error::TooShort { len: 0 }));
    assert_eq!(control_reply(&[0xFF; 24]), Err(Error::ParamsTooLong { params_size: 0xFFFF_FFFF, available: 0 }));
    let b = control(1, 2, 0x10, &[1, 2, 3, 4]);
    for n in 0..b.len() {
        assert!(control_reply(&b[..n]).is_err());
    }
}

#[test]
fn status_error() {
    assert_eq!(status_name(0x55), "NV_ERR_NOT_READY");
    assert_eq!(status_name(0), "NV_OK");
    assert_eq!(status_name(0x1234), "unknown");
    let mut b = control(1, 2, 0x10, &[]);
    b[12] = 0x51;
    let e = control_reply(&b).unwrap_err();
    assert_eq!(e, Error::Status { status: 0x51, cmd: 0x10 });
    let s = format!("{e}");
    assert!(s.contains("0x51") && s.contains("NV_ERR_NO_MEMORY"));
}
