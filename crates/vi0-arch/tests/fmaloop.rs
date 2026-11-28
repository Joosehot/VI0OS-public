use vi0_arch::fmaloop::{build, expected, multiplier, operations, threads, Error, Shape, Tickets, PER_ROUND};
use vi0_arch::{sm70sched, sm70timed};

fn shape(chains: u8, tickets: bool) -> Shape {
    let mut codebook = [0.0f32; 16];
    for (v, c) in codebook.iter_mut().enumerate() {
        *c = 0.9999 + v as f32 * 0.000_005;
    }
    Shape { out: 0x2000_0000, grid: [512, 512], block: [16, 16], chains, per_round: 16, registers_floor: 0, rounds: 1000, mul: 0.999_999, add: 0.5, tickets: tickets.then_some(Tickets { bag: [0x7654_3210, 0xFEDC_BA98, 0, 0], codebook }), timed: None, trace: None }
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

// THE ROUND TRACE: the traced loop stores the untraced loop's words, bit for bit (run in the
// interpreter); outside the trace the instructions are the untraced ones but for delays and the
// branch's offset; the sampled warps store rounds * 2 readings each.
#[test]
fn the_round_trace() {
    use vi0_arch::fmaloop::{trace_layout, TRACE_STRIDE};
    use vi0_arch::sm70sim::{self, Sparse};
    let out = 0x5000_0000u64;
    let t_at = 0x7000_0000u64;
    for (grid, rounds) in [([2u32, 1u32], 3u32), ([TRACE_STRIDE / 2, 4], 2)] {
        let base = Shape { out, grid, block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None };
        let traced = Shape { trace: Some(t_at), ..base };
        let (a, b) = (build(&base).unwrap(), build(&traced).unwrap());
        let fma = |x: f32, y: f32, z: f32| x.mul_add(y, z);
        let n = threads(&base);
        if n <= 512 {
            let mut ma = Sparse::new();
            ma.rule(out, 4 * n, Box::new(|_| 0xDEAD_BEEF));
            let mut mb = Sparse::new();
            mb.rule(out, 4 * n, Box::new(|_| 0xDEAD_BEEF));
            mb.rule(t_at, 1 << 20, Box::new(|_| 0xDEAD_BEEF));
            sm70sim::run_grid(&sm70sim::words_to_code(&a.words).unwrap(), [grid[0], grid[1], 1], [16, 16, 1], 0, &mut ma, &fma, 1 << 32).unwrap();
            sm70sim::run_grid(&sm70sim::words_to_code(&b.words).unwrap(), [grid[0], grid[1], 1], [16, 16, 1], 0, &mut mb, &fma, 1 << 32).unwrap();
            for t in 0..n {
                assert_eq!(mb.word(out + 4 * t), ma.word(out + 4 * t), "thread {t}");
                assert_eq!(mb.word(out + 4 * t), Some(expected(&base, &fma)), "thread {t}");
            }
            let (blocks, warps, r, words) = trace_layout(&traced);
            let total = (blocks * warps * r * words) as u64;
            for w in 0..total {
                assert_ne!(mb.word(t_at + 4 * w), Some(0xDEAD_BEEF), "trace word {w} of {total}");
            }
            assert_eq!(mb.word(t_at + 4 * total), Some(0xDEAD_BEEF));
        }
        // Outside the trace: the untraced instructions but for delays and the branch's offset.
        let ca = insts(&a.words);
        let cb = insts(&b.words);
        let t_ptr = cb.iter().find(|c| c[0] & 0xFFF == 0x986 && c[0] >> 12 & 0xF == 3).map(|c| c[0] >> 24 & 0xFF).unwrap();
        let mut rest = Vec::new();
        let mut j = 0;
        while j < cb.len() {
            if cb[j][0] & 0xFFF == 0x805 {
                j += 3;
                continue;
            }
            if cb[j][0] & 0xFFF == 0x810 && (cb[j][0] >> 16 & 0xFF) == t_ptr && j > 20 {
                j += 1;
                continue;
            }
            rest.push(cb[j]);
            j += 1;
        }
        let strip = |c: &[u32; 4]| -> [u32; 4] {
            let mut v = [c[0], c[1], c[2], c[3] & !(0xF << 9)];
            if c[0] & 0xFFF == 0x947 { v[1] = 0; }
            v
        };
        assert_eq!(rest.len(), ca.len() + 14);
        assert!(rest[14..].iter().zip(&ca).all(|(x, y)| strip(x) == strip(y)));
        println!("TRACE champion grid {grid:?}: kernel {} -> {} instructions; registers {} -> {}; a round {} -> {} instructions", ca.len(), cb.len(), a.registers, b.registers, PER_ROUND + 3, PER_ROUND + 3 + 7);
    }
}
