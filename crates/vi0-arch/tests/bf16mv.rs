use vi0_arch::bf16mv::*;
use vi0_arch::ticketbase::Product;

#[test]
fn pack_two_a_word_first_lower() {
    assert_eq!(pack_bf16(&[0x3f80, 0x4000, 0xbf80]), vec![0x4000_3f80, 0x0000_bf80]);
}

#[test]
fn weight_instruction_counts() {
    assert_eq!(plain_weight_instructions(), 3);
    assert_eq!(lossless_weight_instructions(), 23);
}

#[test]
fn plain_refuses_n_not_multiple_of_16() {
    let p = Product { w: 0x2000_0000, x: 0x4000_0000, y: 0x5000_0000, m: 8, n: 24 };
    assert_eq!(plain(&p, 4, 4), Err(Error::NotMultiple { n: 24 }));
}

#[test]
fn lossless_refuses_stream_past_4gib() {
    let l = Lossless {
        stream: 0xFFFF_F000, offsets: 0x2800_0000, table: 0x2900_0000, plane: 0x3000_0000,
        x: 0x4000_0000, y: 0x5000_0000, m: 8, n: 64,
    };
    assert_eq!(lossless(&l, 0x1000, 4, 4), Err(Error::StreamCrosses4GiB { stream: 0xFFFF_F000, stream_words: 0x1000 }));
}

#[test]
fn both_refuse_three_accumulators() {
    let p = Product { w: 0x2000_0000, x: 0x4000_0000, y: 0x5000_0000, m: 8, n: 64 };
    assert_eq!(plain(&p, 4, 3), Err(Error::Accumulators { accumulators: 3 }));
    let l = Lossless {
        stream: 0x2000_0000, offsets: 0x2800_0000, table: 0x2900_0000, plane: 0x3000_0000,
        x: 0x4000_0000, y: 0x5000_0000, m: 8, n: 64,
    };
    assert_eq!(lossless(&l, 64, 4, 3), Err(Error::Accumulators { accumulators: 3 }));
}

#[test]
fn both_build_at_8192() {
    let p = Product { w: 0x2000_0000, x: 0x4000_0000, y: 0x5000_0000, m: 8192, n: 8192 };
    assert!(plain(&p, 256, 4).is_ok());
    let l = Lossless {
        stream: 0x2000_0000, offsets: 0x2800_0000, table: 0x2900_0000, plane: 0x3000_0000,
        x: 0x4000_0000, y: 0x5000_0000, m: 8192, n: 8192,
    };
    assert!(lossless(&l, 8192 * 8192 / 8, 256, 4).is_ok());
}
