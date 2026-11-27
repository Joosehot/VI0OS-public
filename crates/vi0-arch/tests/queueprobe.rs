// The queue's probe kernels in the interpreter: each must do there exactly what its doc comment
// calls right, so that on the card a different outcome is the card's answer.
use vi0_arch::queueprobe::{self, BLOCKS, THREADS};
use vi0_arch::sm70sim::{self, Memory, Sparse};

const COUNTER: u64 = 0x2000_0000;
const OUT: u64 = 0x5000_0000;
const POISON: u32 = 0xDEAD_BEEF;

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

fn run(words: &[u32], shared: u32) -> Sparse {
    let mut mem = Sparse::new();
    mem.fill(COUNTER, &[0]);
    mem.rule(OUT, 4 * 4096, Box::new(|_| POISON));
    sm70sim::run_grid(&sm70sim::words_to_code(words).unwrap(), [BLOCKS, 1, 1], [THREADS, 1, 1], shared, &mut mem, &fma, 10_000_000).unwrap();
    mem
}

#[test]
fn the_atomic_add() {
    let mut mem = run(&queueprobe::atomic(COUNTER, OUT).unwrap(), 0);
    assert_eq!(mem.load(COUNTER).unwrap(), BLOCKS * THREADS);
    for i in 0..(BLOCKS * THREADS) as u64 {
        assert_eq!(mem.word(OUT + 4 * i).unwrap(), i as u32);
    }
}

#[test]
fn the_predicated_store() {
    let mem = run(&queueprobe::predicated_store(OUT).unwrap(), 0);
    for i in 0..(BLOCKS * THREADS) as u64 {
        assert_eq!(mem.word(OUT + 4 * i).unwrap(), if i % THREADS as u64 == 0 { 0x2222 } else { 0x1111 }, "word {i}");
    }
}

#[test]
fn the_predicated_shared_store() {
    let mem = run(&queueprobe::predicated_shared(OUT).unwrap(), 16);
    for i in 0..(BLOCKS * THREADS) as u64 {
        assert_eq!(mem.word(OUT + 4 * i).unwrap(), 0x700 + (i / THREADS as u64) as u32, "word {i}");
    }
}

#[test]
fn the_predicated_exit() {
    let mem = run(&queueprobe::predicated_exit(OUT).unwrap(), 0);
    for i in 0..(BLOCKS * THREADS) as u64 {
        assert_eq!(mem.word(OUT + 4 * i).unwrap(), if i % (THREADS as u64) < THREADS as u64 / 2 { 0x3333 } else { POISON }, "word {i}");
    }
}

#[test]
fn the_predicated_atomic_add() {
    let mut mem = run(&queueprobe::predicated_atomic(COUNTER, OUT).unwrap(), 0);
    assert_eq!(mem.load(COUNTER).unwrap(), BLOCKS);
    for i in 0..BLOCKS as u64 {
        assert_eq!(mem.word(OUT + 4 * i).unwrap(), 0x500 + i as u32);
    }
    assert_eq!(mem.word(OUT + 4 * BLOCKS as u64).unwrap(), POISON);
}

#[test]
fn the_queue_s_loop() {
    let items = 40u32;
    let mut mem = run(&queueprobe::queue_loop(COUNTER, OUT, items).unwrap(), 16);
    assert_eq!(mem.load(COUNTER).unwrap(), items + BLOCKS);
    for i in 0..(items * THREADS) as u64 {
        assert_eq!(mem.word(OUT + 4 * i).unwrap(), 0x9000 + (i / THREADS as u64) as u32, "word {i}");
    }
    assert_eq!(mem.word(OUT + 4 * (items * THREADS) as u64).unwrap(), POISON);
}
