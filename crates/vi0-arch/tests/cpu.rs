use vi0_arch::cpu::*;

#[test]
fn idt_entry() {
    let e = IdtEntry::new(0x1234_5678_9ABC_DEF0, 0x08, 1, 0, false);
    assert_eq!(e.handler(), 0x1234_5678_9ABC_DEF0);
    assert_eq!(e.type_attr, 0x8E);
    assert_eq!(e.ist, 1);
    assert!(e.present());
    let t = IdtEntry::new(0x1234_5678_9ABC_DEF0, 0x08, 9, 3, true);
    assert_eq!(t.type_attr, 0xEF);
    assert_eq!(t.ist, 1);
    assert!(!IdtEntry::missing().present());
    assert_eq!(std::mem::size_of::<IdtEntry>(), 16);
}

#[test]
fn tss_and_gdt() {
    assert_eq!(tss_descriptor(0, 103), [0x0000_8900_0000_0067, 0]);
    let base = 0xFFFF_8000_1234_5678u64;
    let [w0, w1] = tss_descriptor(base, 103);
    let b = (w0 >> 16) & 0xFF_FFFF | ((w0 >> 56) & 0xFF) << 24 | (w1 & 0xFFFF_FFFF) << 32;
    let l = (w0 & 0xFFFF) | ((w0 >> 48) & 0xF) << 16;
    assert_eq!(b, base);
    assert_eq!(l, 103);
    let g = gdt(0);
    assert_eq!(g[1], 0x00AF_9A00_0000_FFFF);
    assert_eq!(g[1], kernel_code64());
    assert_eq!(g[0], null_descriptor());
}

#[test]
fn exceptions() {
    assert!(has_error_code(14));
    assert!(!has_error_code(3));
    assert_eq!(EXCEPTION_NAMES[14], "Page Fault");
    assert_eq!(page_fault_reason(0b111), "write to a protected page in user mode");
    assert_eq!(
        page_fault_reason(0b10000),
        "read from a non-present page in kernel mode, instruction fetch"
    );
}
