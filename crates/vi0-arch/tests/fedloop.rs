use vi0_arch::fedloop::{self, Shape};
use vi0_arch::sm70timed;

fn codebook(bits: u8) -> Vec<f32> {
    (0..1u32 << bits).map(|v| 1.0 + (v + 1) as f32 / (1u32 << bits) as f32 / 512.0).collect()
}

fn shape(bits: u8, prefetch: bool) -> Shape {
    Shape { out: 0x6000_0000, bags: 0x2000_0000, span: 1 << 20, grid: [512, 512], block: [16, 16], bits, codebook: codebook(bits), tiles: 4096 / fedloop::weights(bits) / 64 * 4, rounds: 64, add: 1.0, prefetch, fixed_bag: None, lookup: true, byte_table: false, timed: None, group: 0, nibble: false }
}

fn bag(i: u32) -> [u32; 4] {
    let w = |k: u32| (4 * i + k).wrapping_mul(0x9E37_79B1).wrapping_add(0x7F4A_7C15);
    [w(0), w(1), w(2), w(3)]
}

#[test]
fn builds_for_every_ticket_size() {
    for bits in [2u8, 4, 8] {
        for prefetch in [false, true] {
            let s = shape(bits, prefetch);
            let b = fedloop::build(&s).unwrap_or_else(|e| panic!("{bits} bits: {e}"));
            let w = fedloop::weights(bits);
            assert_eq!(b.round_instructions, w + 3);
            assert_eq!(b.registers, 32 + w + 2);
            assert_eq!(b.shared_bytes, 4 << bits);
            // A tile: at most 3 instructions a weight, the load and its pointer, the counters and the branch.
            assert!(b.open_instructions <= 3 * w + 10, "{} to open a tile of {w}", b.open_instructions);
            assert_eq!(fedloop::threads(&s), 8192 * 8192);
            assert_eq!(fedloop::operations(&s), fedloop::threads(&s) * s.tiles as u64 * 64 * w as u64 * 2);
        }
    }
}

#[test]
fn branches_go_to_the_round_and_the_tile() {
    let s = shape(4, true);
    let b = fedloop::build(&s).unwrap();
    let code: Vec<[u32; 4]> = b.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
    let targets: Vec<(usize, usize)> = sm70timed::targets(&code).unwrap().iter().enumerate().filter_map(|(i, t)| t.map(|t| (i, t))).collect();
    assert_eq!(targets.len(), 2);
    let (round_bra, round_top) = targets[0];
    let (tile_bra, tile_top) = targets[1];
    assert_eq!(round_bra + 1 - round_top, b.round_instructions as usize);
    assert_eq!(tile_bra, round_bra + 2);
    assert_eq!(tile_bra + 1 - tile_top, (b.round_instructions + b.open_instructions) as usize);
}

#[test]
fn tickets_follow_the_bag_layout() {
    let words = [0x7654_3210, 0xFEDC_BA98, 0x0123_4567, 0x89AB_CDEF];
    assert_eq!(fedloop::ticket(4, &words, 0), 0);
    assert_eq!(fedloop::ticket(4, &words, 9), 9);
    assert_eq!(fedloop::ticket(4, &words, 31), 8);
    assert_eq!(fedloop::ticket(8, &words, 1), 0x32);
    assert_eq!(fedloop::ticket(8, &words, 15), 0x89);
    assert_eq!(fedloop::ticket(2, &words, 2), 1);
    assert_eq!(fedloop::ticket(2, &words, 63), 2);
}

#[test]
fn the_word_tells_threads_tiles_and_rounds_apart() {
    let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
    for bits in [2u8, 4, 8] {
        let s = shape(bits, true);
        let whole = fedloop::expected(&s, 5, &bag, &fma);
        assert!(f32::from_bits(whole).is_finite());
        assert_ne!(whole, fedloop::expected(&s, 6, &bag, &fma));
        assert_ne!(whole, fedloop::expected(&Shape { tiles: s.tiles - 1, ..s.clone() }, 5, &bag, &fma));
        assert_ne!(whole, fedloop::expected(&Shape { rounds: s.rounds - 1, ..s.clone() }, 5, &bag, &fma));
        assert_ne!(whole, fedloop::expected(&Shape { rounds: 1, ..s.clone() }, 5, &bag, &fma));
        // Prefetching changes when the bag is asked for, never the result.
        assert_eq!(whole, fedloop::expected(&Shape { prefetch: false, ..s.clone() }, 5, &bag, &fma));
    }
}

#[test]
fn refusals() {
    let s = shape(4, true);
    assert!(fedloop::build(&Shape { bits: 3, ..s.clone() }).is_err());
    assert!(fedloop::build(&Shape { span: 1000, ..s.clone() }).is_err());
    assert!(fedloop::build(&Shape { tiles: 0, ..s.clone() }).is_err());
    assert!(fedloop::build(&Shape { codebook: vec![1.0; 4], ..s.clone() }).is_err());
    assert!(fedloop::build(&Shape { bags: 0x2000_0004, ..s.clone() }).is_err());
    assert!(fedloop::build(&Shape { out: 0xF000_0004, ..s }).is_err());
}

// What `vi0os card boot --bench-fed` launches must build at the card's addresses and fit a code slot.
#[test]
fn the_card_s_fed_benchmark_builds() {
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let c = bags + (128 << 20) + 6 * (64 << 20) + 2 * (256 << 20);
    for (bits, uses, prefetch) in [(4u8, 64u32, true), (2, 64, true), (4, 16, true), (4, 256, true), (4, 64, false), (8, 64, true)] {
        let levels = 1u32 << bits;
        let s = Shape { out: c, bags, span: 1 << 23, grid: [512, 512], block: [16, 16], bits, codebook: (0..levels).map(|v| 1.0 + (v + 1) as f32 / levels as f32 / 1024.0).collect(), tiles: 16384 / uses / fedloop::weights(bits), rounds: uses, add: 1.0, prefetch, fixed_bag: None, lookup: true, byte_table: false, timed: None, group: 0, nibble: false };
        let b = fedloop::build(&s).unwrap_or_else(|e| panic!("{bits} bits, {uses} uses: {e}"));
        assert!(b.words.len() * 4 <= 0x4000, "{} bytes", b.words.len() * 4);
        assert_eq!(fedloop::multiply_adds(&s), 16384);
        assert_eq!(fedloop::operations(&s), 1 << 41);
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let whole = fedloop::expected(&s, 77, &bag, &fma);
        assert!(f32::from_bits(whole).is_finite());
        assert_ne!(whole, fedloop::expected(&Shape { rounds: uses - 1, ..s.clone() }, 77, &bag, &fma));
        assert_ne!(whole, fedloop::expected(&s, 78, &bag, &fma));
    }
}
