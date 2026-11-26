use vi0_arch::rpc::*;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[test]
fn encodes_and_decodes() {
    let m = encode(GSP_RM_CONTROL, 5, &[1, 2, 3]);
    assert_eq!(m.len(), 35);
    assert_eq!(words(&m[..32]), [0x0300_0000, 0x4350_5256, 35, 76, 0xFFFF_FFFF, 0xFFFF_FFFF, 5, 0]);
    assert_eq!(&m[32..], &[1, 2, 3]);
    let m = encode(73, 9, &[7, 8]);
    let h = Header { header_version: 0x0300_0000, signature: 0x4350_5256, length: 34, function: 73, result: 0xFFFF_FFFF, result_private: 0xFFFF_FFFF, sequence: 9, spare: 0 };
    assert_eq!(decode(&m), Ok((h, &[7u8, 8][..])));
}

#[test]
fn refuses_garbage() {
    assert_eq!(decode(&[0u8; 31]), Err(Error::TooShort { len: 31 }));
    let mut m = encode(1, 0, &[]);
    m[4] = 0;
    assert_eq!(decode(&m), Err(Error::BadSignature { found: 0x4350_5200 }));
    assert!(decode(&[]).is_err());
    assert!(decode(&[0xFF; 64]).is_err());
    let m = encode(1, 0, &[1, 2, 3, 4]);
    for len in 0..m.len() {
        assert!(decode(&m[..len]).is_err());
    }
}

#[test]
fn splits_into_continuations() {
    let parts = split(GSP_RM_ALLOC, 7, &[0xAB; 100], 72);
    assert_eq!(parts.len(), 3);
    let got: Vec<(u32, u32, usize)> = parts.iter().map(|p| { let (h, b) = decode(p).unwrap(); (h.function, h.sequence, b.len()) }).collect();
    assert_eq!(got, [(103, 7, 40), (71, 8, 40), (71, 9, 20)]);
    assert_eq!(split(1, 0, &[], 72).len(), 1);
}

#[test]
fn names_functions() {
    assert_eq!(function_name(0x1002), "GSP_RUN_CPU_SEQUENCER");
    assert_eq!(function_name(9999), "unknown");
    assert!(is_event(0x1001));
    assert!(!is_event(76));
}
