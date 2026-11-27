use vi0_arch::grpromote::*;

fn u32_at(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64_at(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

#[test]
fn entries_follow_the_rules() {
    assert_eq!(entry_for(0, 0x5000, 0x1_0000_0000, Some(0x20_0000), true),
        Entry { buffer_id: 0, phys_address: 0x1_0000_0000, size: 0x5000, virt_address: 0x20_0000, initialize: true, nonmapped: false });
    assert_eq!(entry_for(10, 0x1000, 0xABC000, Some(0x40_0000), true),
        Entry { buffer_id: 10, phys_address: 0xABC000, size: 0x1000, virt_address: 0, initialize: true, nonmapped: true });
    assert_eq!(entry_for(4, 0x8000, 0x123000, Some(0x60_0000), false),
        Entry { buffer_id: 4, phys_address: 0, size: 0, virt_address: 0x60_0000, initialize: false, nonmapped: false });
    assert!(must_stay_unmapped(10) && must_stay_unmapped(11) && !must_stay_unmapped(0) && !must_stay_unmapped(12));
}

#[test]
fn params_layout() {
    let b = params(0xC1D0_0001, 0xCAFE_0002, &[entry_for(0, 0x5000, 0x1_0000_0000, Some(0x20_0000), true)]).unwrap();
    assert_eq!(b.len(), PROMOTE_PARAMS_LEN);
    assert_eq!(b.len(), 560);
    assert_eq!(u32_at(&b, 0), 1);
    assert_eq!(u32_at(&b, 4), 0);
    assert_eq!(u32_at(&b, 12), 0xC1D0_0001);
    assert_eq!(u32_at(&b, 16), 0xCAFE_0002);
    assert_eq!(u32_at(&b, 40), 1);
    assert_eq!(u64_at(&b, 48), 0x1_0000_0000);
    assert_eq!(u64_at(&b, 56), 0x20_0000);
    assert_eq!(u64_at(&b, 64), 0x5000);
    assert_eq!(u32_at(&b, 72), 4);
    assert_eq!(&b[76..80], &[0, 0, 1, 0]);
    assert!(b[80..].iter().all(|&x| x == 0));
    assert!(b[20..40].iter().all(|&x| x == 0) && b[44..48].iter().all(|&x| x == 0));
}

#[test]
fn params_errors() {
    assert_eq!(params(1, 2, &[entry_for(4, 0, 0, None, false); 17]), Err(Error::TooManyEntries { count: 17, max: 16 }));
    assert!(params(1, 2, &[entry_for(4, 0, 0, None, false); 16]).is_ok());
    let e = params(1, 2, &[entry_for(0x1_0000, 0, 0, None, false)]).unwrap_err();
    assert_eq!(e, Error::BufferIdTooLarge { index: 0, buffer_id: 0x1_0000 });
    assert!(!format!("{e}").is_empty());
}
