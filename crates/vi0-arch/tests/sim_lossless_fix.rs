// The lossless gladiators with the feeding fix, in the interpreter. THE OWNER'S RULE: the output
// must be BIT-IDENTICAL to the uncompressed BF16 weights' output; a single different bit fails.
use vi0_arch::gemvseg::{self, Weights};
use vi0_arch::lossless;
use vi0_arch::lossloop::{self, Coded};
use vi0_arch::sm70sim::{self, Sparse};

const STREAM: u64 = 0x2000_0000;
const OFFSETS: u64 = 0x2800_0000;
const TABLE: u64 = 0x2900_0000;
const PLANE: u64 = 0x3000_0000;
const W: u64 = 0x3800_0000;
const X: u64 = 0x4000_0000;
const Y: u64 = 0x5000_0000;
const STATS: u64 = 0x6000_0000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        self.next() as f32 / 4_294_967_296.0
    }
}

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn bell(count: usize, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..count).map(|_| ((((0..12).map(|_| r.unit()).sum::<f32>() - 6.0) * 0.05).to_bits() >> 16) as u16).collect()
}

/// The weights coded as segments of `seg`, written into a memory.
fn coded(weights: &[u16], seg: u32, mem: &mut Sparse) -> (Coded, lossless::Packed) {
    let segments = (weights.len() / seg as usize) as u32;
    let packed = lossless::encode(weights, segments, seg).unwrap();
    mem.fill(STREAM, &packed.stream);
    mem.fill(OFFSETS, &packed.row_offsets);
    mem.fill(TABLE, &packed.table);
    mem.fill(PLANE, &packed.plane);
    (Coded { stream: STREAM, stream_words: packed.stream.len() as u32, offsets: OFFSETS, table: TABLE, plane: PLANE }, packed)
}

#[test]
fn the_loop_fed_by_lossless_gladiators_is_the_uncompressed_weights_bit_for_bit() {
    for (seg, span, tiles, rounds, timed) in [(16u32, 64u32, 5u32, 1u32, false), (64, 32, 3, 2, true), (32, 16, 4, 1, true), (128, 8, 2, 3, false)] {
        let weights = bell((seg * span) as usize, seg as u64);
        let mut mem = Sparse::new();
        let (c, packed) = coded(&weights, seg, &mut mem);
        assert_eq!(lossless::decode(&packed).unwrap(), weights);
        let shape = lossloop::Shape { out: Y, coded: c, span, seg, grid: [2, 1], block: [16, 16], tiles, rounds, add: 1.0, timed: if timed { Some(STATS) } else { None } };
        let built = lossloop::build(&shape).unwrap_or_else(|e| panic!("seg {seg}: {e}"));
        mem.rule(Y, 4 * lossloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
        mem.rule(STATS, 32, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 1, 1], [16, 16, 1], built.shared_bytes, &mut mem, &fma, 500_000_000).unwrap_or_else(|e| panic!("seg {seg}: {e}"));
        let uncompressed = |s: u32| -> Vec<u16> { weights[(s * seg) as usize..((s + 1) * seg) as usize].to_vec() };
        for t in 0..lossloop::threads(&shape) {
            assert_eq!(mem.word(Y + 4 * t).unwrap(), lossloop::expected(&shape, t, &uncompressed, &fma), "seg {seg}: thread {t}");
        }
        if timed {
            for k in 0..4 {
                let v = mem.word(STATS + 4 * k).unwrap();
                assert!(v != 0xDEAD_BEEF && v > 0, "stage {k}: {v}");
            }
        }
    }
}

#[test]
fn the_gemv_lossless_and_uncompressed_give_the_same_bits() {
    for (m, n, chunks, seg) in [(16u32, 256u32, 16u32, 16u32), (32, 512, 8, 64), (64, 128, 4, 32), (8, 1024, 32, 32), (256, 64, 1, 64)] {
        let weights = bell((m * n) as usize, (m + n + chunks) as u64);
        let mut r = Rng(99);
        let x: Vec<f32> = (0..n).map(|_| r.unit() * 2.0 - 1.0).collect();
        let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
        let mut outs = Vec::new();
        for lossless_weights in [false, true] {
            let mut mem = Sparse::new();
            mem.fill(X, &xb);
            mem.rule(Y, 4 * m as u64, Box::new(|_| 0xDEAD_BEEF));
            let w = if lossless_weights {
                Weights::Lossless { coded: coded(&weights, seg, &mut mem).0, seg }
            } else {
                mem.fill(W, &vi0_arch::bf16mv::pack_bf16(&weights));
                Weights::Plain { w: W }
            };
            let s = gemvseg::Shape { weights: w, x: X, y: Y, m, n, chunks, threads: 256, x_shared: false, timed: Some(STATS) };
            let built = gemvseg::build(&s).unwrap_or_else(|e| panic!("{m}x{n} c{chunks}: {e}"));
            let (g, b) = gemvseg::grid(&s);
            mem.rule(STATS, 16 * g[0] as u64, Box::new(|_| 0xDEAD_BEEF));
            sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), g, b, built.shared_bytes, &mut mem, &fma, 500_000_000).unwrap_or_else(|e| panic!("{m}x{n} c{chunks} lossless {lossless_weights}: {e}"));
            let y: Vec<u32> = (0..m).map(|row| mem.word(Y + 4 * row as u64).unwrap()).collect();
            for row in 0..m as usize {
                let want = gemvseg::expected_row(&weights[row * n as usize..(row + 1) * n as usize], &x, chunks, &fma);
                assert_eq!(y[row], want, "{m}x{n} c{chunks} lossless {lossless_weights}: y[{row}]");
            }
            outs.push(y);
        }
        assert_eq!(outs[0], outs[1], "{m}x{n} c{chunks}: the lossless kernel and the uncompressed one differ");
    }
}

// The card's shapes build and fit.
#[test]
fn the_card_s_shapes_build() {
    let base = 0x1fc0_3000u64 + 8 * 4096;
    let side = base + (128 << 20);
    let big = side + 6 * (64 << 20);
    let c = Coded { stream: big, stream_words: 16 << 20, offsets: side, table: side + (8 << 20), plane: base };
    for seg in [64u32] {
        for timed in [None, Some(side + (16 << 20))] {
            let shape = lossloop::Shape { out: big + 2 * (256 << 20), coded: c, span: 1 << 18, seg, grid: [512, 512], block: [16, 16], tiles: 4, rounds: 1, add: 1.0, timed };
            let b = lossloop::build(&shape).unwrap();
            assert!(b.words.len() * 4 <= 0x4000, "loop: {} bytes", b.words.len() * 4);
            for chunks in [4u32, 8, 16] {
                for w in [Weights::Plain { w: big + (256 << 20) }, Weights::Lossless { coded: c, seg }] {
                    let s = gemvseg::Shape { weights: w, x: side + (32 << 20), y: big + 2 * (256 << 20), m: 8192, n: 8192, chunks, threads: 256, x_shared: false, timed };
                    let b = gemvseg::build(&s).unwrap_or_else(|e| panic!("{e}"));
                    assert!(b.words.len() * 4 <= 0x4000, "gemv: {} bytes", b.words.len() * 4);
                }
            }
        }
    }
}

// EVERY KIND OF WEIGHTS through the one GEMV kernel, with many threads a row and many rows a
// block, x in the card's memory or in shared memory: every row against the processor; the
// lossless kernel's rows are the uncompressed BF16 kernel's, bit for bit.
#[test]
fn every_kind_of_weights_through_the_one_gemv() {
    const TW: u64 = 0x3C00_0000;
    const FW: u64 = 0x7000_0000;
    let codebook = [-1.0f32, -1.0 / 3.0, 1.0 / 3.0, 1.0];
    let word = |i: u64| (i as u32).wrapping_mul(0x9E37_79B1).wrapping_add(0x7F4A_7C15) ^ ((i as u32) >> 3);
    for (m, n, chunks, threads, x_shared) in [(32u32, 1024u32, 8u32, 256u32, false), (64, 2048, 8, 512, true), (32, 4096, 32, 512, true), (256, 1024, 1, 256, false), (128, 4096, 4, 512, true), (32, 1024, 8, 256, true)] {
        let weights = bell((m * n) as usize, (m * 7 + n) as u64);
        let mut r = Rng(5);
        let x: Vec<f32> = (0..n).map(|_| r.unit() * 2.0 - 1.0).collect();
        let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
        let mut outs: Vec<(String, Vec<u32>)> = Vec::new();
        for kind in 0..4 {
            let mut mem = Sparse::new();
            mem.fill(X, &xb);
            mem.rule(Y, 4 * m as u64, Box::new(|_| 0xDEAD_BEEF));
            let w = match kind {
                0 => {
                    mem.fill(FW, &weights.iter().map(|w| (*w as u32) << 16).collect::<Vec<_>>());
                    Weights::Float { w: FW }
                }
                1 => {
                    mem.fill(W, &vi0_arch::bf16mv::pack_bf16(&weights));
                    Weights::Plain { w: W }
                }
                2 => {
                    mem.rule(TW, (m * n / 4) as u64, Box::new(move |i| word(i)));
                    Weights::Tickets2 { w: TW, codebook }
                }
                _ => Weights::Lossless { coded: coded(&weights, 64, &mut mem).0, seg: 64 },
            };
            let s = gemvseg::Shape { weights: w, x: X, y: Y, m, n, chunks, threads, x_shared, timed: if kind % 2 == 0 { Some(STATS) } else { None } };
            let built = gemvseg::build(&s).unwrap_or_else(|e| panic!("kind {kind} {m}x{n} c{chunks} t{threads}: {e}"));
            let (g, b) = gemvseg::grid(&s);
            mem.rule(STATS, 16 * g[0] as u64, Box::new(|_| 0xDEAD_BEEF));
            sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), g, b, built.shared_bytes, &mut mem, &fma, 2_000_000_000).unwrap_or_else(|e| panic!("kind {kind} {m}x{n}: {e}"));
            let y: Vec<u32> = (0..m).map(|row| mem.word(Y + 4 * row as u64).unwrap()).collect();
            for row in 0..m as usize {
                let want = if kind == 2 {
                    let vals: Vec<f32> = (0..n as u64).map(|j| { let i = row as u64 * n as u64 + j; codebook[(word(i / 16) >> (2 * (i % 16)) & 3) as usize] }).collect();
                    gemvseg::expected_row_values(&vals, &x, chunks, &fma)
                } else {
                    gemvseg::expected_row(&weights[row * n as usize..(row + 1) * n as usize], &x, chunks, &fma)
                };
                assert_eq!(y[row], want, "kind {kind} {m}x{n} c{chunks} t{threads} xs{x_shared}: y[{row}]");
            }
            outs.push((format!("kind {kind}"), y));
        }
        // Floats, BF16 and lossless hold the same values: the same bits.
        assert_eq!(outs[0].1, outs[1].1, "{m}x{n}: floats and BF16 differ");
        assert_eq!(outs[1].1, outs[3].1, "{m}x{n}: lossless and BF16 differ");
        let (regs, sh) = (gemvseg::build(&gemvseg::Shape { weights: Weights::Plain { w: W }, x: X, y: Y, m, n, chunks, threads, x_shared, timed: None }).unwrap().registers, 0);
        let _ = (regs, sh, gemvseg::occupancy(regs, 4096, threads));
    }
}

// A block whose registers do not fit an SM (run 52) is refused.
#[test]
fn a_block_too_big_for_an_sm_s_registers_is_refused() {
    let s = gemvseg::Shape { weights: Weights::Float { w: 0x7000_0000 }, x: X, y: Y, m: 8192, n: 8192, chunks: 8, threads: 1024, x_shared: true, timed: None };
    assert!(gemvseg::build(&s).is_err());
    assert!(gemvseg::build(&gemvseg::Shape { threads: 512, ..s }).is_ok());
}
