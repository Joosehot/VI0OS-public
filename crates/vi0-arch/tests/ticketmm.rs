use vi0_arch::bags::Layout;
use vi0_arch::ticketmm::*;

fn mx(k: u32) -> Matrices {
    Matrices { w: 0x10000, x: 0x20000, c: 0x40000, m: 8, k, n: 16 }
}

#[test]
fn bag_instruction_counts() {
    assert_eq!(bag_instructions(&Layout { ticket_bits: 4 }), 166);
    assert_eq!(bag_instructions(&Layout { ticket_bits: 2 }), 326);
}

#[test]
fn operation_count() {
    assert_eq!(operations(&Matrices { w: 0, x: 0, c: 0, m: 8, k: 128, n: 16 }), 32768);
}

#[test]
fn builds_2bit_with_registers_and_branch() {
    let l = Layout { ticket_bits: 2 };
    let b = build(&l, &mx(128), &[-1.5, -0.5, 0.5, 1.5], [8, 4]).unwrap();
    assert_eq!(b.kernel.registers, 23);
    assert_eq!(b.shared_bytes, 16);
    let back = -16 * bag_instructions(&l) as i32;
    let want = (((back / 4) as i64 as u64) << 2) as u32;
    let bra = b.kernel.words.chunks(4).find(|c| c[0] & 0xFFF == 0x947).unwrap();
    assert_eq!(bra[1], want);
}

#[test]
fn builds_4bit() {
    let b = build(&Layout { ticket_bits: 4 }, &mx(128), &[0.25; 16], [8, 4]).unwrap();
    assert_eq!(b.kernel.registers, 23);
    assert_eq!(b.shared_bytes, 64);
}

#[test]
fn k_not_multiple_refused() {
    let r = build(&Layout { ticket_bits: 4 }, &mx(100), &[0.0; 16], [8, 4]);
    assert_eq!(r, Err(Error::KNotMultiple { k: 100, bag_weights: 32 }));
    assert!(!format!("{}", r.unwrap_err()).is_empty());
}
