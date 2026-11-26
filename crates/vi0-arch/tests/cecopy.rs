use vi0_arch::cecopy::*;

#[test]
fn handle_and_bind() {
    assert_eq!(AMPERE_DMA_COPY_B, 0x0000_C7B5);
    assert_eq!(handle(), 0xCE00_C7B5);
    assert_eq!(bind_object(), (0x0000, 0xC7B5));
}

#[test]
fn params_and_request() {
    assert_eq!(ALLOC_PARAMS_LEN, 8);
    assert_eq!(alloc_params(0), vec![1, 0, 0, 0, 9, 0, 0, 0]);
    assert_eq!(alloc_params(2), vec![1, 0, 0, 0, 11, 0, 0, 0]);
    let r = alloc_request(0xC1D0_0001, 0xCAFE_0001, 0);
    assert_eq!(r.len(), 40);
    assert_eq!(&r[0..4], &0xC1D0_0001u32.to_le_bytes());
    assert_eq!(&r[4..8], &0xCAFE_0001u32.to_le_bytes());
    assert_eq!(&r[8..12], &0xCE00_C7B5u32.to_le_bytes());
    assert_eq!(&r[12..16], &0xC7B5u32.to_le_bytes());
    assert_eq!(&r[20..24], &8u32.to_le_bytes());
    assert_eq!(&r[32..], &[1, 0, 0, 0, 9, 0, 0, 0]);
}

#[test]
fn launch_value() {
    // NON_PIPELINED 2<<0 | FLUSH 1<<2 | SRC PITCH 1<<7 | DST PITCH 1<<8 | MULTI_LINE 1<<9
    assert_eq!(launch(), (0x0300, 0x2 | 0x4 | 0x80 | 0x100 | 0x200));
    assert_eq!(launch().1, 0x0000_0386);
}

#[test]
fn copy_words() {
    let c = Copy { source: 0x12_3456_7000, destination: 0xFF_0000_1000, pitch: 4096, line_bytes: 4096, lines: 2 };
    assert_eq!(
        copy_methods(&c),
        Ok((0x0400, vec![0x12, 0x3456_7000, 0xFF, 0x0000_1000, 4096, 4096, 4096, 2]))
    );
    assert!(!describe(&c).is_empty());
}

#[test]
fn copy_errors() {
    let c = Copy { source: 1 << 40, destination: 0, pitch: 4096, line_bytes: 4096, lines: 1 };
    assert_eq!(copy_methods(&c), Err(Error::SourceTooHigh { address: 0x100_0000_0000 }));
    let d = Copy { source: 0, destination: 1 << 40, ..c };
    assert_eq!(copy_methods(&d), Err(Error::DestinationTooHigh { address: 1 << 40 }));
    assert_eq!(copy_methods(&Copy { source: 0, line_bytes: 0, ..c }), Err(Error::ZeroLineLength));
    assert_eq!(copy_methods(&Copy { source: 0, lines: 0, ..c }), Err(Error::ZeroLineCount));
}
