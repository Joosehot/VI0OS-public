use vi0_arch::bags::Layout;
use vi0_arch::ticketbase::Product;
use vi0_arch::ticketlut::*;

#[test]
fn table_sizes() {
    assert_eq!(table_words(&Layout { ticket_bits: 2 }, 64), 256);
    assert_eq!(table_words(&Layout { ticket_bits: 4 }, 32), 512);
}

#[test]
fn bag_counts() {
    assert_eq!(bag_instructions(&Layout { ticket_bits: 2 }), 325);
    assert_eq!(bag_instructions(&Layout { ticket_bits: 4 }), 165);
}

#[test]
fn n_not_multiple() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 100 };
    assert_eq!(
        build(&Layout { ticket_bits: 2 }, &p, 0x4000, 8, 1),
        Err(Error::NotMultiple { n: 100, bag_weights: 64 })
    );
}

#[test]
fn bad_accumulators() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 32 };
    let e = build(&Layout { ticket_bits: 4 }, &p, 0x4000, 8, 3);
    assert_eq!(e, Err(Error::Accumulators { accumulators: 3 }));
    assert!(!format!("{}", e.unwrap_err()).is_empty());
}

#[test]
fn table_ends_at_4gib() {
    // 4-bit, n = 32: 512 table words, 0x800 bytes; ending exactly at 2^32 would make the
    // loop's end wrap to 0.
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 32 };
    assert_eq!(
        build(&Layout { ticket_bits: 4 }, &p, 0xFFFF_F800, 8, 1),
        Err(Error::Crosses4GiB { name: "table", address: 0xFFFF_F800, bytes: 0x800 })
    );
}

#[test]
fn table_ends_below_4gib() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 32 };
    assert!(build(&Layout { ticket_bits: 4 }, &p, 0xFFFF_F7FC, 8, 1).is_ok());
}

#[test]
fn row_sum_small() {
    let r = row_sum(&Layout { ticket_bits: 2 }, &[0x1, 0, 0, 0], 2, &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 1.0], 1, &|a, b| a * b, &|a, b| a + b);
    assert_eq!(r.to_bits(), 3.0f32.to_bits());
}

#[test]
fn builds_ok() {
    for bits in [2u8, 4] {
        let l = Layout { ticket_bits: bits };
        let cb: Vec<f32> = (0..(1u32 << bits)).map(|v| v as f32).collect();
        assert!(make_table(&l, 0x2000, 0x10000, 128, &cb, 64).is_ok());
        let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 8, n: 128 };
        assert!(build(&l, &p, 0x10000, 8, 2).is_ok());
    }
}
