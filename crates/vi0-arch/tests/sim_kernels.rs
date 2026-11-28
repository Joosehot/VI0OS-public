// The interpreter against the kernels that ran on the real card and were bit for bit right
// there: it must get exactly what the processor computes for each, for every thread. Then the
// two instructions that have not run on the card (the barrier, the atomic add) by what they
// must do.
use vi0_arch::fpbench::Sched;
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sim::{self, Memory, Sparse};
use vi0_arch::{fedloop, fmaloop, fpmatmul, sm70, sm70bits, sm70ops, sm70sync, sm70timed, tilemm};

const A: u64 = 0x4000_0000;
const B: u64 = 0x3000_0000;
const C: u64 = 0x5000_0000;

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn hash(i: u64, salt: u32) -> u32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^ x >> 13
}

// A float of varied bits between -2 and 2.
fn value(i: u64, salt: u32) -> f32 {
    (hash(i, salt) as f32 / u32::MAX as f32) * 4.0 - 2.0
}

fn av(i: u64) -> f32 {
    value(i, 0x1111)
}

fn bv(i: u64) -> f32 {
    value(i, 0x2222)
}

fn memory(mx: &Matrices) -> Sparse {
    let mut m = Sparse::new();
    m.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| av(i).to_bits()));
    m.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| bv(i).to_bits()));
    m.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0xDEAD_BEEF));
    m
}

fn check_c(mem: &Sparse, mx: &Matrices, accumulators: u8, what: &str) {
    for row in 0..mx.m {
        for col in 0..mx.n {
            let want = fpmatmul::element(&av, &bv, mx.k, mx.n, row, col, accumulators, &fma).to_bits();
            let got = mem.word(mx.c + 4 * (row as u64 * mx.n as u64 + col as u64)).unwrap();
            assert_eq!(got, want, "{what}: C[{row}][{col}]");
        }
    }
}

#[test]
fn the_float_product_one_element_a_thread() {
    let mx = Matrices { a: A, b: B, c: C, m: 16, k: 32, n: 16 };
    for accumulators in [1u8, 4] {
        let k = fpmatmul::build(&mx, [8, 4], &fpmatmul::Tuning { sched: Sched::Timed, accumulators }).unwrap();
        let (grid, block) = vi0_arch::fpkernels::grid_for_matrix(mx.m, mx.n, [8, 4]).unwrap();
        let mut mem = memory(&mx);
        sm70sim::run_grid(&sm70sim::words_to_code(&k.words).unwrap(), grid, block, 0, &mut mem, &fma, 10_000_000).unwrap();
        check_c(&mem, &mx, accumulators, "fpmatmul");
    }
}

#[test]
fn the_register_tiled_product() {
    for (m, k, n, rows, cols, block) in [(16u32, 32u32, 16u32, 1u8, 4u8, [2u32, 2u32]), (16, 32, 16, 4, 4, [2, 2]), (16, 32, 16, 8, 4, [2, 2]), (32, 16, 32, 8, 8, [2, 2])] {
        let mx = Matrices { a: A, b: B, c: C, m, k, n };
        let tile = tilemm::Tile { rows, cols };
        let kernel = tilemm::build(&mx, tile, block, Sched::Timed).unwrap();
        let (grid, blk) = tilemm::grid(&mx, tile, block).unwrap();
        let mut mem = memory(&mx);
        let stats = sm70sim::run_grid(&sm70sim::words_to_code(&kernel.words).unwrap(), grid, blk, 0, &mut mem, &fma, 10_000_000).unwrap();
        check_c(&mem, &mx, 1, "tilemm");
        assert_eq!(stats.global_stores, m as u64 * n as u64);
    }
}

#[test]
fn the_multiply_add_loop() {
    let codebook: [f32; 16] = core::array::from_fn(|v| 2f32.powi(v as i32 - 8));
    let tickets = fmaloop::Tickets { bag: [0xC4D3_E2F1, 0x8897_A6B5, 0, 0], codebook };
    for (chains, with) in [(1u8, None), (2, None), (4, None), (1, Some(tickets))] {
        let shape = fmaloop::Shape { out: C, grid: [2, 2], block: [4, 2], chains, per_round: 16, registers_floor: 0, rounds: 5, mul: 1.0, add: 1.0, tickets: with, timed: None, trace: None };
        let built = fmaloop::build(&shape).unwrap();
        let mut mem = Sparse::new();
        mem.rule(C, 4 * fmaloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 2, 1], [4, 2, 1], built.shared_bytes, &mut mem, &fma, 1_000_000).unwrap();
        let want = fmaloop::expected(&shape, &fma);
        for t in 0..fmaloop::threads(&shape) {
            assert_eq!(mem.word(C + 4 * t).unwrap(), want, "{chains} chains, thread {t}");
        }
    }
}

fn bag(i: u32) -> [u32; 4] {
    [hash(4 * i as u64, 7), hash(4 * i as u64 + 1, 7), hash(4 * i as u64 + 2, 7), hash(4 * i as u64 + 3, 7)]
}

#[test]
fn the_gladiator_on_the_loop() {
    const BAGS: u64 = 0x2000_0000;
    for bits in [2u8, 4, 8] {
        for prefetch in [false, true] {
            let levels = 1u32 << bits;
            let shape = fedloop::Shape { out: C, bags: BAGS, span: 16, grid: [2, 1], block: [4, 2], bits, codebook: (0..levels).map(|v| 1.0 + (v + 1) as f32 / levels as f32 / 1024.0).collect(), tiles: 3, rounds: 2, add: 1.0, prefetch, fixed_bag: None, lookup: true, byte_table: false, timed: None, group: 0, nibble: false };
            let built = fedloop::build(&shape).unwrap();
            let mut mem = Sparse::new();
            mem.rule(BAGS, 16 * 16, Box::new(|w| bag((w / 4) as u32)[(w % 4) as usize]));
            mem.rule(C, 4 * fedloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
            sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 1, 1], [4, 2, 1], built.shared_bytes, &mut mem, &fma, 1_000_000).unwrap();
            for t in 0..fedloop::threads(&shape) {
                assert_eq!(mem.word(C + 4 * t).unwrap(), fedloop::expected(&shape, t, &bag, &fma), "{bits} bits, prefetch {prefetch}, thread {t}");
            }
        }
    }
}

// Every thread stores its index + 0x100 to shared memory, (passes a barrier,) loads the word of
// the thread half a block away and stores it to global memory.
fn neighbour_kernel(threads: u32, with_barrier: bool) -> Vec<sm70::Inst> {
    let mut l = vec![
        sm70ops::s2r(0, sm70ops::SV_TID_X).unwrap(),
        sm70ops::iadd3_imm(1, 0, 0x100).unwrap(),
        sm70ops::shl_imm(2, 0, 2).unwrap(),
        sm70::nop(),
        sm70bits::store_shared_32(Some(2), 1, 0).unwrap(),
    ];
    if with_barrier {
        l.push(sm70sync::bar());
    }
    l.extend([
        sm70ops::iadd3_imm(3, 0, threads / 2).unwrap(),
        sm70bits::lop_imm(3, 3, threads - 1, sm70bits::Logic::And).unwrap(),
        sm70ops::shl_imm(3, 3, 2).unwrap(),
        sm70bits::load_shared_32(5, Some(3), 0).unwrap(),
        sm70::mov_imm(6, C as u32).unwrap(),
        sm70ops::iadd3(6, 6, 2).unwrap(),
        sm70::mov_imm(7, (C >> 32) as u32).unwrap(),
        sm70::nop(),
        sm70::store_global_32(6, 5, 0).unwrap(),
        sm70::exit(),
    ]);
    sm70timed::apply(&mut l).unwrap();
    sm70sync::finish(&mut l).unwrap();
    l
}

#[test]
fn the_barrier_makes_the_other_thread_s_word_visible() {
    let threads = 8u32;
    let mut mem = Sparse::new();
    let stats = sm70sim::run_grid(&neighbour_kernel(threads, true), [1, 1, 1], [threads, 1, 1], 4 * threads, &mut mem, &fma, 10_000).unwrap();
    for t in 0..threads {
        assert_eq!(mem.word(C + 4 * t as u64).unwrap(), 0x100 + (t + threads / 2) % threads, "thread {t}");
    }
    assert!(stats.barriers >= 1);
    // Without the barrier the first half reads words nobody has stored yet.
    let mut mem = Sparse::new();
    sm70sim::run_grid(&neighbour_kernel(threads, false), [1, 1, 1], [threads, 1, 1], 4 * threads, &mut mem, &fma, 10_000).unwrap();
    for t in 0..threads / 2 {
        assert_eq!(mem.word(C + 4 * t as u64).unwrap(), 0xDEAD_BEEF, "thread {t} without the barrier");
    }
}

#[test]
fn the_atomic_add_hands_out_every_number_once() {
    const COUNTER: u64 = 0x2000_0000;
    let mut l = vec![
        sm70::mov_imm(0, COUNTER as u32).unwrap(),
        sm70::mov_imm(1, (COUNTER >> 32) as u32).unwrap(),
        sm70::mov_imm(2, 1).unwrap(),
        sm70sync::atom_add_global_32(3, 0, 0, 2).unwrap(),
        sm70ops::shl_imm(4, 3, 2).unwrap(),
        sm70::mov_imm(6, C as u32).unwrap(),
        sm70ops::iadd3(6, 6, 4).unwrap(),
        sm70::mov_imm(7, (C >> 32) as u32).unwrap(),
        sm70::nop(),
        sm70::store_global_32(6, 3, 0).unwrap(),
        sm70::exit(),
    ];
    sm70timed::apply(&mut l).unwrap();
    let mut mem = Sparse::new();
    mem.fill(COUNTER, &[0]);
    sm70sim::run_grid(&l, [4, 4, 1], [8, 1, 1], 0, &mut mem, &fma, 100_000).unwrap();
    assert_eq!(mem.load(COUNTER).unwrap(), 128);
    for i in 0..128u64 {
        assert_eq!(mem.word(C + 4 * i).unwrap(), i as u32);
    }
}

// The funnel shift (never run on the card): the next 32 bits of a bit stream from bit s of low.
#[test]
fn the_funnel_shift_reads_a_bit_stream() {
    for (lo, hi, s) in [(0x89AB_CDEFu32, 0x0123_4567u32, 0u32), (0x89AB_CDEF, 0x0123_4567, 4), (0xFFFF_0000, 0x0000_00AA, 31), (1, 0x8000_0000, 1)] {
        let mut l = vec![
            sm70::mov_imm(0, lo).unwrap(),
            sm70::mov_imm(1, hi).unwrap(),
            sm70::mov_imm(2, s).unwrap(),
            sm70bits::funnel_right(3, 0, 2, 1).unwrap(),
            sm70::mov_imm(6, C as u32).unwrap(),
            sm70::mov_imm(7, (C >> 32) as u32).unwrap(),
            sm70::nop(),
            sm70::store_global_32(6, 3, 0).unwrap(),
            sm70::exit(),
        ];
        sm70timed::apply(&mut l).unwrap();
        let mut mem = Sparse::new();
        sm70sim::run_grid(&l, [1, 1, 1], [1, 1, 1], 0, &mut mem, &fma, 100).unwrap();
        let want = ((((hi as u64) << 32 | lo as u64) >> s) & 0xFFFF_FFFF) as u32;
        assert_eq!(mem.word(C).unwrap(), want, "lo {lo:#x} hi {hi:#x} shift {s}");
    }
}

// The champion loop's tuning variants: more chains, more multiply-adds a round, a floor on the
// register count. Every thread's word against the processor.
#[test]
fn the_loop_s_tuning_variants() {
    for chains in [1u8, 2, 4, 8, 16] {
        for per_round in [16u32, 32, 64, 128] {
            for floor in [0u32, 64] {
                let shape = fmaloop::Shape { out: C, grid: [2, 2], block: [4, 2], chains, per_round, registers_floor: floor, rounds: 3, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None };
                let built = fmaloop::build(&shape).unwrap();
                assert!(built.registers >= floor);
                assert_eq!(fmaloop::operations(&shape), 32 * 3 * per_round as u64 * 2);
                let mut mem = Sparse::new();
                mem.rule(C, 4 * fmaloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
                let stats = sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 2, 1], [4, 2, 1], built.shared_bytes, &mut mem, &fma, 10_000_000).unwrap();
                let want = fmaloop::expected(&shape, &fma);
                // Every chain starts at 1 and adds 1 a multiply-add (the multiplier is 1): the chains' sum is chains + all multiply-adds.
                assert_eq!(want, ((chains as u32 + 3 * per_round) as f32).to_bits(), "the test's own idea of the sum, {chains} chains, {per_round} a round");
                for t in 0..fmaloop::threads(&shape) {
                    assert_eq!(mem.word(C + 4 * t).unwrap(), want, "{chains} chains, {per_round} a round, thread {t}");
                }
                let _ = stats;
            }
        }
    }
    assert!(fmaloop::build(&fmaloop::Shape { out: C, grid: [1, 1], block: [4, 2], chains: 3, per_round: 16, registers_floor: 0, rounds: 1, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None }).is_err());
    assert!(fmaloop::build(&fmaloop::Shape { out: C, grid: [1, 1], block: [4, 2], chains: 4, per_round: 48, registers_floor: 0, rounds: 1, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None }).is_err());
}

// The gladiator on the loop with its parts taken away, for finding what costs: a fixed bag (no
// load from memory), and weights set without opening tickets.
#[test]
fn the_gladiator_on_the_loop_with_parts_taken_away() {
    const BAGS: u64 = 0x2000_0000;
    let fixed = [0x0123_4567u32, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210];
    for bits in [2u8, 4, 8] {
        for lookup in [true, false] {
            for prefetch in [false, true] {
                let levels = 1u32 << bits;
                let shape = fedloop::Shape { out: C, bags: BAGS, span: 16, grid: [2, 1], block: [4, 2], bits, codebook: (0..levels).map(|v| 1.0 + (v + 1) as f32 / levels as f32 / 1024.0).collect(), tiles: 3, rounds: 2, add: 1.0, prefetch, fixed_bag: Some(fixed), lookup, byte_table: false, timed: None, group: 0, nibble: false };
                let built = fedloop::build(&shape).unwrap();
                let mut mem = Sparse::new();
                mem.rule(C, 4 * fedloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
                let stats = sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 1, 1], [4, 2, 1], built.shared_bytes, &mut mem, &fma, 1_000_000).unwrap();
                assert_eq!(stats.global_loads, 0, "no load from memory with a fixed bag");
                if !lookup {
                    assert_eq!(stats.shared_loads, 0);
                }
                for t in 0..fedloop::threads(&shape) {
                    assert_eq!(mem.word(C + 4 * t).unwrap(), fedloop::expected(&shape, t, &|_| fixed, &fma), "{bits} bits, lookup {lookup}, thread {t}");
                }
            }
        }
    }
    let s = fedloop::Shape { out: C, bags: BAGS, span: 16, grid: [2, 1], block: [4, 2], bits: 4, codebook: vec![1.0; 16], tiles: 1, rounds: 1, add: 1.0, prefetch: true, fixed_bag: None, lookup: false, byte_table: false, timed: None, group: 0, nibble: false };
    assert!(fedloop::build(&s).is_err());
}

// As `vi0os card boot --fed-decode` runs it: every weight used ONCE (the decode case). In the
// interpreter for a small shape, and built at the card's addresses and size.
#[test]
fn the_gladiators_decoding_on_the_loop() {
    const BAGS: u64 = 0x2000_0000;
    for bits in [2u8, 4, 8] {
        let levels = 1u32 << bits;
        let codebook: Vec<f32> = (0..levels).map(|v| 1.0 + (v + 1) as f32 / levels as f32 / 1024.0).collect();
        let shape = fedloop::Shape { out: C, bags: BAGS, span: 16, grid: [2, 1], block: [4, 2], bits, codebook: codebook.clone(), tiles: 5, rounds: 1, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table: false, timed: None, group: 0, nibble: false };
        let built = fedloop::build(&shape).unwrap();
        let mut mem = Sparse::new();
        mem.rule(BAGS, 16 * 16, Box::new(|w| bag((w / 4) as u32)[(w % 4) as usize]));
        mem.rule(C, 4 * fedloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 1, 1], [4, 2, 1], built.shared_bytes, &mut mem, &fma, 1_000_000).unwrap();
        for t in 0..fedloop::threads(&shape) {
            assert_eq!(mem.word(C + 4 * t).unwrap(), fedloop::expected(&shape, t, &bag, &fma), "{bits} bits, thread {t}");
        }
        // The card's shape.
        let bags_at = 0x1fc0_3000u64 + 8 * 4096;
        let c = bags_at + (128 << 20) + 6 * (64 << 20) + 2 * (256 << 20);
        let card = fedloop::Shape { out: c, bags: bags_at, span: 1 << 23, grid: [512, 512], block: [16, 16], bits, codebook, tiles: 16384 / fedloop::weights(bits), rounds: 1, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table: false, timed: None, group: 0, nibble: false };
        let b = fedloop::build(&card).unwrap();
        assert!(b.words.len() * 4 <= 0x4000);
        assert_eq!(fedloop::operations(&card), 1 << 41);
        let whole = fedloop::expected(&card, 77, &bag, &fma);
        assert!(f32::from_bits(whole).is_finite());
        assert_ne!(whole, fedloop::expected(&fedloop::Shape { tiles: card.tiles - 1, ..card.clone() }, 77, &bag, &fma));
    }
}

// THE BYTE TABLE: four 2-bit tickets opened by one lookup. Every thread's word must be exactly
// what the kernel without the table stores (and the processor computes), with weights used once
// and many times, and twice over to see the same bits run to run.
#[test]
fn the_byte_table_gives_the_same_words() {
    const BAGS: u64 = 0x2000_0000;
    let codebook: Vec<f32> = (0..4u32).map(|v| 1.0 + (v + 1) as f32 / 4.0 / 1024.0).collect();
    for (tiles, rounds, prefetch) in [(5u32, 1u32, true), (3, 4, true), (4, 1, false)] {
        let mut words: Vec<Vec<u32>> = Vec::new();
        for byte_table in [false, true, true] {
            let shape = fedloop::Shape { out: C, bags: BAGS, span: 64, grid: [2, 1], block: [16, 16], bits: 2, codebook: codebook.clone(), tiles, rounds, add: 1.0, prefetch, fixed_bag: None, lookup: true, byte_table, timed: None, group: 0, nibble: false };
            let built = fedloop::build(&shape).unwrap();
            assert_eq!(built.barriers, byte_table as u8);
            let mut mem = Sparse::new();
            mem.rule(BAGS, 16 * 64, Box::new(|w| bag((w / 4) as u32)[(w % 4) as usize]));
            mem.rule(C, 4 * fedloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
            let stats = sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 1, 1], [256, 1, 1].map(|v| v).into_iter().enumerate().map(|(i, _)| [16u32, 16, 1][i]).collect::<Vec<_>>().try_into().unwrap(), built.shared_bytes, &mut mem, &fma, 100_000_000).unwrap();
            let got: Vec<u32> = (0..fedloop::threads(&shape)).map(|t| mem.word(C + 4 * t).unwrap()).collect();
            for (t, w) in got.iter().enumerate() {
                assert_eq!(*w, fedloop::expected(&shape, t as u64, &bag, &fma), "table {byte_table}, tiles {tiles}, rounds {rounds}, thread {t}");
            }
            if byte_table {
                // 16 lookups of 128 bits a tile a thread, and the table's build: 4 small lookups a thread.
                assert_eq!(stats.shared_loads, fedloop::threads(&shape) * (16 * tiles as u64 + 4));
                assert!(built.open_instructions < 3 * 64, "{} instructions to open a tile", built.open_instructions);
            }
            words.push(got);
        }
        assert_eq!(words[0], words[1]);
        assert_eq!(words[1], words[2]);
    }
    // Refused: other ticket sizes, other block sizes.
    let s = fedloop::Shape { out: C, bags: BAGS, span: 64, grid: [2, 1], block: [16, 16], bits: 4, codebook: vec![1.0; 16], tiles: 1, rounds: 1, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table: true, timed: None, group: 0, nibble: false };
    assert!(fedloop::build(&s).is_err());
    assert!(fedloop::build(&fedloop::Shape { bits: 2, codebook: codebook.clone(), block: [8, 8], ..s }).is_err());
}

// THE STAGE TIMING in the gladiator feeding kernel: the result is untouched, and thread 0 of every
// block stores four sums that add up to the cycles between its first and last reading.
#[test]
fn the_feeding_kernel_times_its_stages() {
    const BAGS: u64 = 0x2000_0000;
    const STATS: u64 = 0x6000_0000;
    let codebook: Vec<f32> = (0..4u32).map(|v| 1.0 + (v + 1) as f32 / 4.0 / 1024.0).collect();
    for byte_table in [false, true] {
        for (tiles, rounds) in [(6u32, 1u32), (2, 8)] {
            let shape = fedloop::Shape { out: C, bags: BAGS, span: 64, grid: [3, 1], block: [16, 16], bits: 2, codebook: codebook.clone(), tiles, rounds, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table, timed: Some(STATS), group: 0, nibble: false };
            let built = fedloop::build(&shape).unwrap();
            let mut mem = Sparse::new();
            mem.rule(BAGS, 16 * 64, Box::new(|w| bag((w / 4) as u32)[(w % 4) as usize]));
            mem.rule(C, 4 * fedloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
            mem.rule(STATS, 16 * 3, Box::new(|_| 0xDEAD_BEEF));
            sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [3, 1, 1], [16, 16, 1], built.shared_bytes, &mut mem, &fma, 100_000_000).unwrap();
            for t in 0..fedloop::threads(&shape) {
                assert_eq!(mem.word(C + 4 * t).unwrap(), fedloop::expected(&shape, t, &bag, &fma), "thread {t}");
            }
            for block in 0..3u64 {
                let sums: Vec<u32> = (0..4).map(|k| mem.word(STATS + 16 * block + 4 * k).unwrap()).collect();
                assert!(sums.iter().all(|v| *v != 0xDEAD_BEEF && *v > 0 && *v < 10_000_000), "block {block}: {sums:?}");
                // The multiply-adds' stage holds at least the multiply-adds of thread 0 itself.
                assert!(sums[2] as u64 >= tiles as u64 * rounds as u64 * 64, "block {block}: {sums:?}");
            }
        }
    }
}

// GROUPS (fewer registers) and THE NIBBLE TABLE (two tickets a conflict-free 64-bit lookup):
// every thread's word against the processor, weights used once and many times, with the stage
// timing in, twice over for the same bits; and the card's shapes build with fewer registers.
#[test]
fn groups_and_the_nibble_table() {
    const BAGS: u64 = 0x2000_0000;
    const STATS: u64 = 0x6000_0000;
    let codebook: Vec<f32> = (0..4u32).map(|v| 1.0 + (v + 1) as f32 / 4.0 / 1024.0).collect();
    for (tiles, rounds) in [(5u32, 1u32), (2, 6)] {
        for (group, nibble) in [(16u32, false), (16, true), (32, true), (0, true), (32, false)] {
            let mut runs: Vec<Vec<u32>> = Vec::new();
            for _ in 0..2 {
                let shape = fedloop::Shape { out: C, bags: BAGS, span: 64, grid: [2, 1], block: [16, 16], bits: 2, codebook: codebook.clone(), tiles, rounds, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table: false, timed: Some(STATS), group, nibble };
                let built = fedloop::build(&shape).unwrap_or_else(|e| panic!("group {group} nibble {nibble}: {e}"));
                let mut mem = Sparse::new();
                mem.rule(BAGS, 16 * 64, Box::new(|w| bag((w / 4) as u32)[(w % 4) as usize]));
                mem.rule(C, 4 * fedloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
                mem.rule(STATS, 16 * 2, Box::new(|_| 0xDEAD_BEEF));
                let stats = sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 1, 1], [16, 16, 1], built.shared_bytes, &mut mem, &fma, 100_000_000).unwrap();
                let got: Vec<u32> = (0..fedloop::threads(&shape)).map(|t| mem.word(C + 4 * t).unwrap()).collect();
                for (t, w) in got.iter().enumerate() {
                    assert_eq!(*w, fedloop::expected(&shape, t as u64, &bag, &fma), "group {group} nibble {nibble} tiles {tiles} rounds {rounds}: thread {t}");
                }
                if nibble {
                    // 32 lookups a bag a thread (two tickets each), nothing else from shared memory.
                    assert_eq!(stats.shared_loads, fedloop::threads(&shape) * 32 * tiles as u64, "group {group}");
                }
                runs.push(got);
            }
            assert_eq!(runs[0], runs[1]);
        }
    }
    // The card's shapes: fewer registers with groups of 16.
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let c = bags + (128 << 20) + 6 * (64 << 20) + 2 * (256 << 20);
    let stats = bags + (128 << 20);
    for uses in [1u32, 64] {
        let mut regs = Vec::new();
        for (group, nibble) in [(0u32, false), (16, false), (16, true)] {
            let s = fedloop::Shape { out: c, bags, span: 1 << 23, grid: [512, 512], block: [16, 16], bits: 2, codebook: codebook.clone(), tiles: 16384 / uses / 64, rounds: uses, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table: false, timed: Some(stats), group, nibble };
            let b = fedloop::build(&s).unwrap();
            assert!(b.words.len() * 4 <= 0x4000, "{} bytes", b.words.len() * 4);
            regs.push(b.registers);
        }
        assert_eq!(regs, vec![32 + 64 + 7 + 2, 32 + 16 + 7 + 2, 32 + 16 + 7 + 2], "uses {uses}");
    }
    // Refusals.
    let s = fedloop::Shape { out: C, bags: BAGS, span: 64, grid: [2, 1], block: [16, 16], bits: 4, codebook: vec![1.0; 16], tiles: 1, rounds: 1, add: 1.0, prefetch: true, fixed_bag: None, lookup: true, byte_table: false, timed: None, group: 0, nibble: true };
    assert!(fedloop::build(&s).is_err());
    assert!(fedloop::build(&fedloop::Shape { bits: 2, codebook: codebook.clone(), nibble: false, group: 12, ..s.clone() }).is_err());
}

// THE CHAMPION WITH STAGE TIMING: the same word in every thread, and four stage sums from thread 0
// of every block, the loop's the biggest.
#[test]
fn the_champion_times_its_stages() {
    const STATS: u64 = 0x6000_0000;
    let plain = fmaloop::Shape { out: C, grid: [2, 2], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 20, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None };
    let timed = fmaloop::Shape { timed: Some(STATS), ..plain };
    for shape in [plain, timed] {
        let built = fmaloop::build(&shape).unwrap();
        let mut mem = Sparse::new();
        mem.rule(C, 4 * fmaloop::threads(&shape), Box::new(|_| 0xDEAD_BEEF));
        mem.rule(STATS, 16 * 4, Box::new(|_| 0xDEAD_BEEF));
        sm70sim::run_grid(&sm70sim::words_to_code(&built.words).unwrap(), [2, 2, 1], [16, 16, 1], built.shared_bytes, &mut mem, &fma, 100_000_000).unwrap();
        let want = fmaloop::expected(&shape, &fma);
        for t in 0..fmaloop::threads(&shape) {
            assert_eq!(mem.word(C + 4 * t).unwrap(), want, "thread {t}");
        }
        if shape.timed.is_some() {
            assert_eq!(built.registers, 46 + 1 + vi0_arch::sm70::RESERVED_GPRS);
            for block in 0..4u64 {
                let sums: Vec<u32> = (0..4).map(|k| mem.word(STATS + 16 * block + 4 * k).unwrap()).collect();
                assert!(sums.iter().all(|v| *v != 0xDEAD_BEEF && *v > 0), "block {block}: {sums:?}");
                assert!(sums[1] > sums[0] && sums[1] > sums[2] && sums[1] > sums[3], "block {block}: {sums:?}");
            }
        }
    }
}
