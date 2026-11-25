use vi0_arch::acpi::*;

fn table(sig: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut t = vec![0u8; 36];
    t[0..4].copy_from_slice(sig);
    t.extend_from_slice(body);
    let len = t.len() as u32;
    t[4..8].copy_from_slice(&len.to_le_bytes());
    let sum = t.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    t[9] = 0u8.wrapping_sub(sum);
    t
}

#[test]
fn checksums() {
    assert!(checksum_ok(&[0x01, 0xFF]));
    assert!(!checksum_ok(&[0x01]));
}

#[test]
fn errors() {
    assert_eq!(parse_header(&[0u8; 10]), Err(AcpiError::TooShort));
    assert_eq!(
        parse_rsdp(b"XSD PTR \0\0\0\0\0\0\0\0\0\0\0\0"),
        Err(AcpiError::BadSignature)
    );
    let mut t = table(b"TEST", &[]);
    assert_eq!(t.len(), 36);
    assert!(parse_header(&t).is_ok());
    t[9] = t[9].wrapping_add(1);
    assert_eq!(parse_header(&t), Err(AcpiError::BadChecksum));
}

#[test]
fn xsdt_three_entries() {
    let mut body = Vec::new();
    for a in [0x1000u64, 0x2000, 0x3000] {
        body.extend_from_slice(&a.to_le_bytes());
    }
    let t = table(b"XSDT", &body);
    assert_eq!(xsdt_entries(&t), Ok(vec![0x1000, 0x2000, 0x3000]));
    assert_eq!(rsdt_entries(&t), Err(AcpiError::BadSignature));
    assert_eq!(xsdt_entries(&t[..40]), Err(AcpiError::TooShort));
}
