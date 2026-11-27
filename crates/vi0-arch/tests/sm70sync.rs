use vi0_arch::sm70sync::*;

#[test]
fn bar_words() {
    let b = bar();
    assert_eq!(b, [0x7b1d, 0, 0, vi0_arch::sm70::nop()[3]]);
    assert!(is_bar(&b));
    assert!(!is_atom(&b));
    assert_eq!(describe(&b), Some("BAR.SYNC".into()));
}

#[test]
fn atom_fields() {
    let a = atom_add_global_32(4, 2, 0x10, 7).unwrap();
    assert_eq!(a[0], 0x020479a8);
    assert_eq!(a[1] & 0xFF, 7);
    assert_eq!(a[1] >> 8, 0x10);
    assert!(is_atom(&a));
    let n = atom_add_global_32(9, 6, -16, 3).unwrap();
    assert_eq!(n[0] >> 16 & 0xFF, 9);
    assert_eq!(n[0] >> 24, 6);
    assert_eq!(n[1] & 0xFF, 3);
    assert_eq!(n[1] >> 8, (-16i32 as u32) & 0xFF_FFFF);
}

#[test]
fn refusals() {
    assert_eq!(atom_add_global_32(4, 3, 0, 7), Err(Error::PairUnaligned { reg: 3 }));
    assert_eq!(atom_add_global_32(255, 2, 0, 7), Err(Error::Register { field: "dst", reg: 255 }));
    assert!(matches!(atom_add_global_32(4, 2, 0x80_0000, 7), Err(Error::Offset { .. })));
}

#[test]
fn uses_and_describe() {
    let a = atom_add_global_32(5, 2, 0x10, 7).unwrap();
    assert_eq!(describe(&a), Some("ATOMG.ADD R5, [R2.64+0x10], R7".into()));
    let u = uses(&a).unwrap();
    assert_eq!(u.kind, vi0_arch::sm70sched::Kind::Load);
    assert_eq!(u.writes, vec![5]);
    assert!(u.reads.contains(&2) && u.reads.contains(&3) && u.reads.contains(&7));
    let ub = uses(&bar()).unwrap();
    assert_eq!(ub.kind, vi0_arch::sm70sched::Kind::Nop);
    assert!(ub.reads.is_empty() && ub.writes.is_empty());
    assert!(uses(&vi0_arch::sm70::nop()).is_none());
}

#[test]
fn finish_only_bar() {
    let mut code = [vi0_arch::sm70::nop(), bar(), vi0_arch::sm70::exit()];
    let before = code;
    finish(&mut code).unwrap();
    assert_eq!(code[0], before[0]);
    assert_eq!(code[2], before[2]);
    assert_eq!(code[1][..3], before[1][..3]);
    let d = vi0_arch::sm70sched::read(code[1][3]);
    // The word the card obeyed in run 45: delay 6, yield, nothing waited on.
    assert!(d.yld);
    assert_eq!(d.wait_mask, 0);
    assert_eq!(d.delay, 6);
    assert_eq!((d.wr_bar, d.rd_bar), (None, None));
    assert_eq!(code[1][3], BAR_SCHED);
}
