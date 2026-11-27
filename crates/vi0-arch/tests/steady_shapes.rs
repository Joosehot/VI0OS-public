// The band kernels `vi0os card boot --steady` launches must build at the addresses the host
// program gives them: 8 bands of 1024 rows of the 8192 product, for each of the three kernels.
use vi0_arch::bags::{self, Layout};
use vi0_arch::fpbench::Sched;
use vi0_arch::{fpkernels, fpmatmul, sm70timed, ticketmm};

#[test]
fn the_card_s_steady_run_builds() {
    const D: u32 = 8192;
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let small = bags + (128 << 20);            // the 4096 set: 6 x 64 MiB
    let x = small + 6 * (64 << 20);
    let (wp, c) = (x + (256 << 20), x + 2 * (256 << 20));
    assert!(c + (256 << 20) <= 0x1_0000_0000);
    let two = Layout { ticket_bits: 2 };
    let row_words = bags::row_words(&two, D).unwrap() as u64;
    let codebook = bags::codebook_uniform(-1.0, 1.0, 4);
    for band in 0..8u64 {
        let r0 = band * 1024;
        let mx = fpkernels::Matrices { a: wp + r0 * 4 * D as u64, b: x, c: c + r0 * 4 * D as u64, m: 1024, k: D, n: D };
        assert!(fpkernels::matmul(&mx, [32, 8]).unwrap_or_else(|e| panic!("plain band {band}: {e}")).words.len() * 4 <= 0x2800);
        fpmatmul::build(&mx, [16, 16], &fpmatmul::Tuning { sched: Sched::Timed, accumulators: 4 }).unwrap_or_else(|e| panic!("tuned band {band}: {e}"));
        let b = ticketmm::build(&two, &ticketmm::Matrices { w: bags + 4 * r0 * row_words, x, c: c + r0 * 4 * D as u64, m: 1024, k: D, n: D }, &codebook, [16, 16]).unwrap_or_else(|e| panic!("gladiator band {band}: {e}"));
        let mut code: Vec<[u32; 4]> = b.kernel.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
        sm70timed::apply(&mut code).unwrap();
        assert!(code.len() * 16 <= 0x2800);
    }
    fpkernels::grid_for_matrix(1024, D, [32, 8]).unwrap();
    fpkernels::grid_for_matrix(1024, D, [16, 16]).unwrap();
    assert!(8 * 4 * 1024 * row_words <= 128 << 20);
}
