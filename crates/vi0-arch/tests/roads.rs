use vi0_arch::bags::Layout;
use vi0_arch::roads::*;
use vi0_arch::ticketbase::Product;

#[test]
fn unit_index_by_hand() {
    assert_eq!(LANES, 32);
    assert_eq!(unit_index(0, 0, 32), 0);
    assert_eq!(unit_index(31, 0, 32), 31);
    assert_eq!(unit_index(32, 0, 32), 1024);
    assert_eq!(unit_index(63, 1, 32), 1087);
}

#[test]
fn bag_units_cases() {
    assert_eq!(bag_units(&Layout { ticket_bits: 2 }, 128), Ok(2));
    assert_eq!(bag_units(&Layout { ticket_bits: 4 }, 128), Ok(4));
    assert_eq!(bag_units(&Layout { ticket_bits: 4 }, 100), Err(Error::Columns { n: 100, multiple: 32 }));
}

#[test]
fn plain_builds_and_refuses() {
    let p = Product { w: 0x1000_0000, x: 0x2000_0000, y: 0x3000_0000, m: 64, n: 128 };
    for acc in [1u8, 2, 4] {
        let b = plain(&p, 32, acc).unwrap();
        assert_eq!(b.kernel.registers, 24);
        assert_eq!(b.kernel.words.len() % 4, 0);
    }
    assert_eq!(plain(&p, 32, 3), Err(Error::Accumulators { accumulators: 3 }));
    assert_eq!(plain(&Product { m: 40, ..p }, 32, 1), Err(Error::Rows { m: 40 }));
    assert_eq!(plain(&p, 48, 1), Err(Error::BlockX { block_x: 48 }));
}

#[test]
fn booth_and_decode_build() {
    let p = Product { w: 0x1000_0000, x: 0x2000_0000, y: 0x3000_0000, m: 64, n: 128 };
    for bits in [2u8, 4] {
        let l = Layout { ticket_bits: bits };
        let cb: Vec<f32> = (0..1u32 << bits).map(|i| i as f32 * 0.5 - 1.0).collect();
        for acc in [1u8, 2, 4] {
            let b = booth(&l, &p, &cb, 32, acc).unwrap();
            assert_eq!(b.shared_bytes, 4 * cb.len() as u32);
        }
        let d = decode(&l, 0x1000_0000, 0x4000_0000, 64, 128, &cb, 32).unwrap();
        assert_eq!(d.kernel.registers, 15);
        assert_eq!(booth(&l, &p, &cb[..1], 32, 1), Err(Error::Codebook { needed: 1 << bits, given: 1 }));
    }
}
