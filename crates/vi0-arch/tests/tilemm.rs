use vi0_arch::fpbench::Sched;
use vi0_arch::fpkernels::Matrices;
use vi0_arch::tilemm::*;

const MX: Matrices = Matrices { a: 0x4000_0000, b: 0x3000_0000, c: 0x5000_0000, m: 8192, k: 8192, n: 8192 };

#[test]
fn counts() {
    assert_eq!(step_instructions(Tile { rows: 8, cols: 8 }), 79);
    assert_eq!(step_loads(Tile { rows: 8, cols: 8 }), 10);
    assert_eq!(grid(&MX, Tile { rows: 8, cols: 8 }, [16, 16]), Ok(([64, 64, 1], [16, 16, 1])));
    assert_eq!(operations(&MX), 2 * 8192u64 * 8192 * 8192);
}

#[test]
fn kernels() {
    for (r, c) in [(1u8, 4u8), (4, 4), (8, 4), (8, 8)] {
        let t = Tile { rows: r, cols: c };
        assert_eq!(grid(&MX, t, [16, 16]).unwrap().0, [8192 / (c as u32 * 16), 8192 / (r as u32 * 16), 1]);
        for s in [Sched::Timed, Sched::Serial { delay: 15 }] {
            let k = build(&MX, t, [16, 16], s).unwrap();
            assert_eq!(k.words.len() % 4, 0);
            let rc = (r * c) as u32;
            assert_eq!(k.registers, 27 + rc + 1 + vi0_arch::sm70::RESERVED_GPRS);
            let code: Vec<[u32; 4]> = k.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
            let tg = vi0_arch::sm70timed::targets(&code).unwrap();
            let br: Vec<(usize, usize)> = tg.iter().enumerate().filter_map(|(i, t)| t.map(|t| (i, t))).collect();
            assert_eq!(br.len(), 1);
            let (bi, bt) = br[0];
            assert!(bt <= bi);
            assert_eq!((bi + 1 - bt) as u32, step_instructions(t));
            assert_eq!(code[bt..=bi].iter().filter(|i| i[0] & 0xFFF == 0x223).count() as u32, rc);
            let st: Vec<usize> = (bi + 1..code.len()).filter(|&i| code[i][0] & 0xFFF == 0x986).collect();
            assert_eq!(st.len() as u32, rc);
            assert!(st.iter().all(|&i| code[i - 1][0] & 0xFFF == 0x918));
            if r == 8 && c == 8 { assert!(k.words.len() * 4 <= 0x2800); assert_eq!(k.registers, 94); }
        }
    }
}

#[test]
fn refusals() {
    let t = Tile { rows: 8, cols: 8 };
    assert_eq!(build(&MX, Tile { rows: 3, cols: 4 }, [16, 16], Sched::Timed), Err(Error::Tile { rows: 3, cols: 4 }));
    assert!(build(&Matrices { k: 400_000, m: 128, n: 128, ..MX }, t, [16, 16], Sched::Timed).is_err());
    assert!(build(&Matrices { b: 0x3000_0004, ..MX }, t, [16, 16], Sched::Timed).is_err());
    assert!(build(&Matrices { n: 8192 + 4, ..MX }, t, [16, 16], Sched::Timed).is_err());
    assert!(grid(&Matrices { n: 8192 + 4, ..MX }, t, [16, 16]).is_err());
}

// What `vi0os card boot --lightning1` launches must build at the card's addresses and fit a code slot.
#[test]
fn the_card_s_lightning_step_1_builds() {
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let small = bags + (128 << 20);
    let large = small + 6 * (64 << 20);
    for (d, x, bytes) in [(4096u32, small, 64u64 << 20), (8192, large, 256 << 20)] {
        let mx = Matrices { a: x + bytes, b: x, c: x + 2 * bytes, m: d, k: d, n: d };
        for (rows, cols, block) in [(1u8, 4u8, [16u32, 16u32]), (4, 4, [16, 16]), (8, 4, [16, 16]), (8, 8, [16, 16]), (8, 8, [8, 8])] {
            let t = Tile { rows, cols };
            let k = build(&mx, t, block, Sched::Timed).unwrap_or_else(|e| panic!("{rows} x {cols} at {d}: {e}"));
            assert!(k.words.len() * 4 <= 0x2800);
            let (g, b) = grid(&mx, t, block).unwrap();
            assert_eq!(g[0] as u64 * b[0] as u64 * cols as u64, d as u64);
            assert_eq!(g[1] as u64 * b[1] as u64 * rows as u64, d as u64);
        }
    }
}
