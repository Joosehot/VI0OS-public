use vi0_arch::rmobjects::*;

#[test]
fn classes() {
    assert_eq!((NV01_ROOT, NV01_DEVICE_0, NV20_SUBDEVICE_0), (0, 0x80, 0x2080));
}

#[test]
fn handles() {
    assert_eq!(client_handle(0), 0xC1D0_0000);
    assert_eq!(client_handle(5), 0xC1D0_0005);
    assert_eq!(device_handle(0xC1D0_0000), 0xDE1D_0000);
    assert_eq!(subdevice_handle(0xC1D0_0000), 0x5D1D_0000);
}

#[test]
fn client() {
    let b = client_params(0xC1D0_0001);
    assert_eq!(b.len(), 108);
    assert_eq!(b.len(), CLIENT_PARAMS_LEN);
    assert_eq!(&b[0..4], &[0x01, 0x00, 0xD0, 0xC1]);
    assert_eq!(&b[4..8], &[0xFF; 4]);
    assert!(b[8..].iter().all(|&x| x == 0));
}

#[test]
fn device() {
    let b = device_params(0xC1D0_0001);
    assert_eq!(b.len(), 56);
    assert_eq!(b.len(), DEVICE_PARAMS_LEN);
    assert_eq!(&b[4..8], &[0x01, 0x00, 0xD0, 0xC1]);
    assert!(b[..4].iter().chain(&b[8..]).all(|&x| x == 0));
}

#[test]
fn subdevice() {
    assert_eq!(subdevice_params(), vec![0, 0, 0, 0]);
    assert_eq!(SUBDEVICE_PARAMS_LEN, 4);
}
