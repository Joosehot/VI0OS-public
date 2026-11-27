use vi0_arch::grinfo::*;

fn put(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn request_and_short() {
    assert_eq!(info_request(), vec![0u8; 1600]);
    assert_eq!(INFO_PARAMS_LEN, 1600);
    assert_eq!(GET_CONTEXT_BUFFERS_INFO, 0x2080_0a32);
    assert_eq!(info_reply(&[0u8; 199]), Err(Error::TooShort { len: 199, need: 200 }));
}

#[test]
fn zero_sizes() {
    let v = info_reply(&[0u8; 200]).unwrap();
    assert_eq!(v.len(), 9);
    assert_eq!(v[0], CtxBuf { engine_id: 0, buffer_id: 0, name: "MAIN", size: 0x40000, align: 0x10000, global: false, init: true, read_only: false });
    assert_eq!((v[1].name, v[1].align), ("PAGEPOOL", 0x1000));
    assert_eq!((v[4].name, v[4].align), ("ATTRIBUTE_CB", 1));
    assert_eq!(describe(&v)[0], "MAIN (engine 0x00, buffer 0): 256 KiB, align 0x10000, local, init, rw");
}

#[test]
fn rules() {
    let mut b = vec![0u8; 1600];
    put(&mut b, 0, 0x1234);
    put(&mut b, 0x13 * 8, 0x30000);
    put(&mut b, 0x0d * 8, 0x200000);
    let v = info_reply(&b).unwrap();
    assert_eq!((v[0].size, v[0].align), (0x42000, 0x10000));
    assert_eq!((v[4].size, v[4].align), (0x30000, 0x40000));
    assert_eq!((v[1].size, v[1].align), (0x200000, 0x200000));
    let u = v[8];
    assert_eq!((u.name, u.engine_id, u.buffer_id), ("UNRESTRICTED_PRIV_ACCESS_MAP", 0x18, 11));
    assert!(u.global && u.init && u.read_only);
}

#[test]
fn garbage_does_not_panic() {
    for n in 0..300 {
        let b: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        let _ = info_reply(&b);
    }
    let _ = describe(&info_reply(&[0xFFu8; 1600]).unwrap());
}
