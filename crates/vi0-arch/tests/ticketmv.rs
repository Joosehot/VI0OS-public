use vi0_arch::bags::Layout;
use vi0_arch::ticketbase::Product;
use vi0_arch::ticketmv::*;

fn cb(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32 * 0.5 - 1.0).collect()
}

#[test]
fn bag_instruction_counts() {
    assert_eq!(bag_instructions(&Layout { ticket_bits: 4 }, Way::Booth), 142);
    assert_eq!(bag_instructions(&Layout { ticket_bits: 2 }, Way::Booth), 278);
    assert_eq!(bag_instructions(&Layout { ticket_bits: 2 }, Way::Pocket), 534);
}

#[test]
fn pocket_needs_two_bits() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 128 };
    assert_eq!(
        build(&Layout { ticket_bits: 4 }, Way::Pocket, &p, &cb(16), 8, 1),
        Err(Error::PocketNeeds2Bit { ticket_bits: 4 })
    );
}

#[test]
fn n_not_multiple_of_bag() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 100 };
    assert_eq!(
        build(&Layout { ticket_bits: 2 }, Way::Booth, &p, &cb(4), 8, 1),
        Err(Error::NotMultiple { n: 100, bag_weights: 64 })
    );
}

#[test]
fn builds_and_shared_bytes() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 128 };
    for acc in [1u8, 2, 4] {
        let b = build(&Layout { ticket_bits: 4 }, Way::Booth, &p, &cb(16), 8, acc).unwrap();
        assert_eq!(b.shared_bytes, 64);
        let b = build(&Layout { ticket_bits: 2 }, Way::Booth, &p, &cb(4), 8, acc).unwrap();
        assert_eq!(b.shared_bytes, 16);
        let b = build(&Layout { ticket_bits: 2 }, Way::Pocket, &p, &cb(4), 8, acc).unwrap();
        assert_eq!(b.shared_bytes, 0);
        assert!(!b.kernel.words.is_empty() && b.kernel.words.len() % 4 == 0);
    }
}
