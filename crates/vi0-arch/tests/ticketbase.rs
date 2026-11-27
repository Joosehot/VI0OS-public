use vi0_arch::ticketbase::*;

#[test]
fn word_rule() {
    assert_eq!(word(&WordRule { mul: 3, add: 1 }, 5), 16);
    assert_eq!(word(&WordRule { mul: 3, add: 1 }, (1u64 << 32) + 5), 16);
}

#[test]
fn grids() {
    assert_eq!(grid(64, 16), Ok(([4, 1, 1], [16, 1, 1])));
    assert_eq!(grid(65, 16), Err(Error::NotMultiple { count: 65, block_x: 16 }));
}

#[test]
fn plain_columns() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 16, n: 48 };
    assert_eq!(plain(&p, 16, 1), Err(Error::Columns { n: 48, multiple: 32 }));
}

#[test]
fn plain_builds() {
    let p = Product { w: 0x1000, x: 0x2000, y: 0x3000, m: 16, n: 64 };
    for acc in [1u8, 2, 4] {
        let b = plain(&p, 16, acc).unwrap();
        assert_eq!(b.shared_bytes, 0);
        assert_eq!(b.kernel.words.len() % 4, 0);
    }
}

#[test]
fn fill_builds() {
    let b = fill_words(0x1000, 0, 64, &WordRule { mul: 0x9E37_79B1, add: 7 }, 16).unwrap();
    assert_eq!(b.shared_bytes, 0);
    assert!(!b.kernel.listing.is_empty());
}
