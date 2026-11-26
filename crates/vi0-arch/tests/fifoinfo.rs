use vi0_arch::fifoinfo::*;

#[test]
fn request() {
    let r = table_request(5);
    assert_eq!(r.len(), TABLE_PARAMS_LEN);
    assert_eq!(&r[..4], &[5, 0, 0, 0]);
    assert!(r[4..].iter().all(|&b| b == 0));
    assert_eq!(method_buffer_request(), vec![0u8; METHOD_BUFFER_PARAMS_LEN]);
}

#[test]
fn types() {
    assert_eq!(rm_to_nv2080(0x1d), Some(0x13));
    assert_eq!(rm_to_nv2080(0x09), Some(0x09));
    assert_eq!(rm_to_nv2080(0x3d), Some(0x33));
    assert_eq!(rm_to_nv2080(0x3e), None);
    assert_eq!(engine_type_name(0x13), "NVDEC0");
    assert_eq!(engine_type_name(0x22), "SW");
    assert_eq!(engine_type_name(0x99), "unknown");
}

#[test]
fn reply() {
    assert_eq!(table_reply(&[0u8; 11]), Err(Error::TooShort { what: "device info table", len: 11, need: 12 }));
    let mut b = vec![0u8; TABLE_PARAMS_LEN];
    b[4] = 33;
    assert_eq!(table_reply(&b), Err(Error::TooManyEntries { count: 33, max: 32 }));
    b[0] = 2;
    b[4] = 1;
    b[8] = 1;
    let e = ENTRIES_OFFSET;
    let put = |b: &mut Vec<u8>, i: usize, v: u32| b[e + i * 4..e + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut b, 0, 0xab12);
    put(&mut b, 2, 0x1d);
    put(&mut b, 3, 4);
    put(&mut b, 4, 7);
    put(&mut b, 6, 9);
    put(&mut b, 10, 0);
    put(&mut b, 11, 0x0001_0000);
    b[e + 84..e + 90].copy_from_slice(b"NVDEC0");
    let t = table_reply(&b).unwrap();
    assert!(t.more);
    assert_eq!(t.next_index, 3);
    let g = &t.engines[0];
    assert_eq!((g.engine_type, g.runlist, g.mmu_fault_id, g.reset, g.inst, g.runlist_pri_base), (0x13, 4, 7, 9, 0, 0x10000));
    assert_eq!(g.eng_desc, 0xab12);
    assert_eq!(g.name, "NVDEC0");
    let lines = describe(&t.engines);
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("desc 0xab12"));
    for n in 0..64 { let _ = table_reply(&vec![0xFF; n * 53]); }
    assert_eq!(method_buffer_reply(&[0, 0x10, 0, 0]), Ok(0x1000));
    assert_eq!(method_buffer_reply(&[1, 2]), Err(Error::TooShort { what: "method buffer size", len: 2, need: 4 }));
}
