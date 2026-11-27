use vi0_arch::lossless::*;

#[test]
fn split_join_cases() {
    assert_eq!(split(0x3F80), (0x00, 0x7F));
    assert_eq!(split(0xBF81), (0x81, 0x7F));
    assert_eq!(join(0x81, 0x7F), 0xBF81);
    assert_eq!(to_f32_bits(0x3F80), 0x3F80_0000);
    for w in 0..=u16::MAX {
        let (sm, e) = split(w);
        assert_eq!(join(sm, e), w);
    }
}

#[test]
fn single_value_code() {
    let mut counts = [0u64; 256];
    counts[127] = 5;
    let lengths = code_lengths(&counts).unwrap();
    for (v, &l) in lengths.iter().enumerate() {
        assert_eq!(l, if v == 127 { 1 } else { 0 });
    }
    let t = table(&lengths).unwrap();
    assert_eq!(t.len(), TABLE_WORDS);
    for (i, &e) in t.iter().enumerate() {
        assert_eq!(e, if i % 2 == 0 { (1 << 8) | 127 } else { 0 });
    }
}

#[test]
fn canonical_cases() {
    let mut lengths = [0u8; 256];
    lengths[3] = 1;
    lengths[9] = 1;
    let codes = canonical(&lengths).unwrap();
    assert_eq!(codes[3], 0);
    assert_eq!(codes[9], 1);
    let mut bad = [0u8; 256];
    bad[0] = 13;
    assert_eq!(canonical(&bad), Err(Error::LengthTooLong { value: 0, length: 13 }));
}

#[test]
fn round_trip_and_refusals() {
    let w: Vec<u16> = (0..32u32).map(|i| join((i * 37) as u8, 120 + (i % 5) as u8)).collect();
    let p = encode(&w, 2, 16).unwrap();
    assert_eq!(decode(&p).unwrap(), w);
    assert_eq!(*p.row_offsets.last().unwrap() as usize + 2, p.stream.len());
    assert_eq!(encode(&w, 1, 32).is_ok(), true);
    assert_eq!(encode(&w[..24], 1, 24), Err(Error::NotMultipleOf16 { n: 24 }));
    assert!(matches!(encode(&w, 1, 16), Err(Error::WeightCount { .. })));
    assert_eq!(encode(&[], 0, 16), Err(Error::NoWeights));
}
