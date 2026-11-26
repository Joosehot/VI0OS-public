use vi0_arch::pushbuf::*;

#[test]
fn constants() {
    assert_eq!(SUBCHANNEL_COPY, 4);
    assert_eq!(SET_OBJECT, 0x0000);
}

#[test]
fn headers() {
    assert_eq!(incrementing(4, 0x0000, 1), Ok(0x2001_8000));
    assert_eq!(non_incrementing(0, 0x0010, 2), Ok(0x6002_0004));
    assert_eq!(immediate(4, 0x0300, 0x186), Ok(0x8186_80C0));
}

#[test]
fn errors() {
    assert_eq!(incrementing(8, 0, 1), Err(Error::Subchannel { subchannel: 8 }));
    assert_eq!(incrementing(0, 0x302, 1), Err(Error::Unaligned { method: 0x302 }));
    assert_eq!(incrementing(0, 0x4000, 1), Err(Error::Method { method: 0x4000 }));
    assert_eq!(incrementing(0, 0, 0x2000), Err(Error::Count { count: 0x2000 }));
    assert_eq!(immediate(0, 0, 0x2000), Err(Error::Value { value: 0x2000 }));
}

#[test]
fn pusher() {
    let mut p = Pusher::new();
    p.methods(4, 0x0400, &[1, 2]).unwrap();
    assert_eq!(p.words(), &[0x2002_8100, 1, 2]);
    assert_eq!(p.bytes(), vec![0x00, 0x81, 0x02, 0x20, 1, 0, 0, 0, 2, 0, 0, 0]);
    assert!(p.immediate(9, 0, 0).is_err());
    assert_eq!(p.words().len(), 3);
    p.immediate(4, 0x0300, 0x186).unwrap();
    assert_eq!(p.words()[3], 0x8186_80C0);
}
