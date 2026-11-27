// The kernels `vi0os card boot --full` launches must build at the addresses the host program
// gives them, for every setting and both sizes, and fit the regions.
use vi0_arch::bags::{self, Layout};
use vi0_arch::fpbench::Sched;
use vi0_arch::{fpkernels, fpmatmul, sm70timed, ticketbase, ticketmm};

#[test]
fn the_card_s_full_benchmark_builds_and_fits() {
    let bags_va = 0x1fc0_3000u64 + 8 * 4096;
    let mut va = bags_va + (128 << 20);
    let mut unique = std::collections::HashSet::new();
    let blocks: [[u32; 2]; 4] = [[16, 16], [32, 8], [32, 32], [8, 32]];
    for d in [4096u32, 8192] {
        let bytes = 4 * d as u64 * d as u64;
        let (x, wp) = (va, va + bytes);
        let c: Vec<u64> = (0..4u64).map(|r| va + bytes * (2 + r)).collect();
        va += 6 * bytes;
        let mx = |c: u64| fpkernels::Matrices { a: wp, b: x, c, m: d, k: d, n: d };
        ticketbase::decode_bags(&Layout { ticket_bits: 4 }, bags_va, wp, d * (d / 32), &bags::codebook_uniform(-1.0, 1.0, 16), 1024).unwrap();
        for block in blocks {
            fpkernels::grid_for_matrix(d, d, block).unwrap();
            for c in &c {
                unique.insert(fpkernels::matmul(&mx(*c), block).unwrap_or_else(|e| panic!("plain {d} {block:?}: {e}")).words);
                for accumulators in [2u8, 4] {
                    unique.insert(fpmatmul::build(&mx(*c), block, &fpmatmul::Tuning { sched: Sched::Timed, accumulators }).unwrap_or_else(|e| panic!("tuned {d} {block:?}: {e}")).words);
                }
            }
        }
        for bits in [2u8, 4] {
            let layout = Layout { ticket_bits: bits };
            let codebook = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).unwrap());
            assert!(4 * d as u64 * bags::row_words(&layout, d).unwrap() as u64 <= 128 << 20);
            for block in [blocks[0], blocks[1], blocks[2]] {
                for c in &c {
                    let b = ticketmm::build(&layout, &ticketmm::Matrices { w: bags_va, x, c: *c, m: d, k: d, n: d }, &codebook, block).unwrap_or_else(|e| panic!("gladiator {d} {bits} {block:?}: {e}"));
                    assert!(b.kernel.words.len() * 4 <= 0x2800 && b.kernel.registers <= 255);
                    let mut code: Vec<[u32; 4]> = b.kernel.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
                    sm70timed::apply(&mut code).unwrap_or_else(|e| panic!("gladiator's real scheduling {d} {bits} {block:?}: {e}"));
                    unique.insert(b.kernel.words);
                    unique.insert(code.concat());
                }
            }
        }
    }
    assert!(va <= 0x1_0000_0000, "the regions end at {va:#x}");
    let launches = 9 + 1 + 16 + 64 + 2 + 24 * 12 + 8 * 104u64;
    std::println!("{launches} launches, {} kernels with different code, the regions end at {va:#x}", unique.len());
    assert!((unique.len() as u64 + 110) * 0x2800 <= 900 * 4096, "{} kernels", unique.len());
    assert!(launches * 0x100 <= 400 * 4096 && launches * 16 <= 8 * 4096);
}
