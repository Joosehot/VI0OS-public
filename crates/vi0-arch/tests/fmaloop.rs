use vi0_arch::fmaloop::{build, expected, multiplier, operations, threads, Error, Shape, Tickets, PER_ROUND};
use vi0_arch::{sm70sched, sm70timed};

fn shape(chains: u8, tickets: bool) -> Shape {
    let mut codebook = [0.0f32; 16];
    for (v, c) in codebook.iter_mut().enumerate() {
        *c = 0.9999 + v as f32 * 0.000_005;
    }
    Shape { out: 0x2000_0000, grid: [512, 512], block: [16, 16], chains, per_round: 16, registers_floor: 0, rounds: 1000, mul: 0.999_999, add: 0.5, tickets: tickets.then_some(Tickets { bag: [0x7654_3210, 0xFEDC_BA98, 0, 0], codebook }), timed: None }
}

fn insts(words: &[u32]) -> Vec<[u32; 4]> { words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect() }

#[test]
fn builds_and_branches_to_the_round_s_first_instruction() {
    for tickets in [false, true] {
        for chains in [1u8, 2, 4] {
            let s = shape(chains, tickets);
            let b = build(&s).unwrap();
            let code = insts(&b.words);
            assert!(code.len() * 16 <= 0x2800, "{} bytes", code.len() * 16);
            let targets = sm70timed::targets(&code).unwrap();
            let (branch, target) = targets.iter().enumerate().find_map(|(i, t)| t.map(|t| (i, t))).unwrap();
            // The round is PER_ROUND multiply-adds (4 instructions each with tickets), the counter, the compare, the branch.
            let body = PER_ROUND as usize * if tickets { 4 } else { 1 } + 3;
            assert_eq!(branch + 1 - target, body);
            // The round's first instruction is an FFMA (0x223), or with tickets the first ticket's shift (SHF, 0x819).
            assert_eq!(code[target][0] & 0xFFF, if tickets { 0x819 } else { 0x223 });
            assert_eq!(b.registers, if tickets { 29 } else { 21 });
            assert_eq!(b.shared_bytes, if tickets { 64 } else { 0 });
            // The compare keeps the delay NAK's scheduling puts before its branch.
            assert!(sm70sched::read(code[branch - 1][3]).delay >= 13);
        }
    }
}

#[test]
fn counts_and_the_expected_word() {
    let s = shape(4, false);
    assert_eq!(threads(&s), 8192 * 8192);
    assert_eq!(operations(&s), 8192 * 8192 * 1000 * 16 * 2);
    let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
    // One chain of 16000 steps, by hand.
    let mut acc = 1.0f32;
    for _ in 0..16000 {
        acc = acc.mul_add(0.999_999, 0.5);
    }
    assert_eq!(expected(&shape(1, false), &fma), acc.to_bits());
    // Four chains of 4000 steps each, summed in pairs.
    let mut one = 1.0f32;
    for _ in 0..4000 {
        one = one.mul_add(0.999_999, 0.5);
    }
    assert_eq!(expected(&s, &fma), ((one + one) + (one + one)).to_bits());
    // With tickets, multiply-add i takes codebook[ticket i]: the bag's first words hold tickets 0..15 in order.
    let t = shape(1, true);
    for i in 0..16 {
        assert_eq!(multiplier(&t, i), 0.9999 + i as f32 * 0.000_005);
    }
}

#[test]
fn errors() {
    assert_eq!(build(&Shape { chains: 3, ..shape(1, false) }), Err(Error::Chains { chains: 3 }));
    assert_eq!(build(&Shape { rounds: 0, ..shape(1, false) }), Err(Error::Rounds));
    assert!(matches!(build(&Shape { block: [64, 32], ..shape(1, false) }), Err(Error::Layout { .. })));
    assert!(matches!(build(&Shape { out: 0xF800_0000, ..shape(1, false) }), Err(Error::Out { .. })));
}
