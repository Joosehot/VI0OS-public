use vi0_arch::gmmu::*;

fn bump() -> impl FnMut(usize) -> Option<u64> {
    let mut next = 0x1000u64;
    move |_| { let a = next; next += 0x1000; Some(a) }
}

fn word(t: &[(u64, Vec<u8>)], addr: u64, off: usize) -> u64 {
    let b = &t.iter().find(|(a, _)| *a == addr).expect("table").1;
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[test]
fn entries_and_indices() {
    assert_eq!(index(0x20_3000, 4), 3);
    assert_eq!(index(0x20_0000, 3), 1);
    assert_eq!(index(1u64 << 47, 0), 1);
    assert_eq!(table_bytes(0), 32);
    assert_eq!(table_bytes(3), 4096);
    assert_eq!(pte(0x1234_5000, false), 0x0123_4501);
    assert_eq!(pte(0x1234_5000, true), 0x0123_4541);
    assert_eq!(pde(0x10000), 0x1002);
    assert_eq!(pd0_entry(0x2000), [0, 0, 0, 0, 0, 0, 0, 0, 0x02, 0x02, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn reserve_and_errors() {
    let mut a = bump();
    let mut t = Tables::new(&mut a).unwrap();
    assert_eq!(t.root, 0x1000);
    assert_eq!(t.reserve(&mut a, 0x2000_0000, 29).unwrap(), vec![(0x1000, 32, 47), (0x2000, 4096, 38), (0x3000, 4096, 29)]);
    assert_eq!(t.map(&mut a, 0x1001, 0x5000, 1, false), Err(Error::Unaligned { what: "va", value: 0x1001 }));
    assert!(matches!(t.map(&mut a, 1u64 << 49, 0x5000, 1, false), Err(Error::OutOfReach { .. })));
    assert!(matches!(t.reserve(&mut a, 0, 13), Err(Error::BadPageShift { shift: 13 })));
}

#[test]
fn unaligned_root_is_refused() {
    let mut a = |_: usize| Some(0x1020u64);
    assert_eq!(Tables::new(&mut a).err(), Some(Error::Unaligned { what: "root page table address", value: 0x1020 }));
}

#[test]
fn unaligned_table_is_refused() {
    let mut first = true;
    let mut a = move |_: usize| {
        if first { first = false; Some(0x1000u64) } else { Some(0x2010u64) }
    };
    let mut t = Tables::new(&mut a).unwrap();
    assert_eq!(t.map(&mut a, 0x20_3000, 0x9000, 1, false), Err(Error::Unaligned { what: "page table address", value: 0x2010 }));
    let w = t.writes();
    assert_eq!(w.len(), 1);
    assert_eq!(word(&w, 0x1000, 0), 0);
}

#[test]
fn map_and_walk() {
    let mut a = bump();
    let mut t = Tables::new(&mut a).unwrap();
    t.map(&mut a, 0x20_3000, 0x9000, 1, false).unwrap();
    let w = t.writes();
    assert_eq!(word(&w, 0x1000, 0), pde(0x2000));
    assert_eq!(word(&w, 0x2000, 0), pde(0x3000));
    assert_eq!(word(&w, 0x3000, 0), pde(0x4000));
    assert_eq!(word(&w, 0x4000, 16), 0);
    assert_eq!(word(&w, 0x4000, 24), pde(0x5000));
    assert_eq!(word(&w, 0x5000, 3 * 8), pte(0x9000, false));
    assert!(t.writes().is_empty());
    assert_eq!(t.map(&mut a, 0x20_3000, 0x9000, 1, false), Err(Error::AlreadyMapped { va: 0x20_3000 }));
}

/// A privileged page carries bit 5, as gp100_vmm_valid sets it (`priv << 5`), beside valid and read-only.
#[test]
fn a_privileged_page() {
    assert_eq!(pte_with(0x31d_a000, false, true), (0x31d_a000 >> 4) | 1 | 1 << 5);
    assert_eq!(pte_with(0x31d_a000, true, true), (0x31d_a000 >> 4) | 1 | 1 << 5 | 1 << 6);
    assert_eq!(pte_with(0x31d_a000, false, false), pte(0x31d_a000, false));
}
