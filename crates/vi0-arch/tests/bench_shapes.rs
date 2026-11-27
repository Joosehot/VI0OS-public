// The kernels `vi0os card boot --bench` launches must build at the addresses the host program
// gives them and fit the code region; its launches must fit the regions.
use vi0_arch::bags::{self, Layout};
use vi0_arch::fpbench::Sched;
use vi0_arch::ticketbase::{self, Product};
use vi0_arch::{fpkernels, fpmatmul, roads, ticketmm, ticketmv};

#[test]
fn the_card_s_benchmark_builds_and_fits() {
    const D: u32 = 4096;
    const M: u32 = 65536;
    const N: u32 = 4096;
    // As the host program lays them out: after the baseline's matrices and 8 pages of marks.
    let bags_va = 0x1fc0_3000u64 + 8 * 4096;
    let plain_va = bags_va + (128 << 20);
    let x_va = plain_va + 4 * M as u64 * N as u64;
    let y_va = x_va + 4 * N as u64;
    let table_va = y_va + 8 * 4 * M as u64;
    let xm_va = table_va + 4 * 16 * N as u64;
    let wp_va = xm_va + (64 << 20);
    let c_va: Vec<u64> = (0..4u64).map(|r| wp_va + (64 << 20) * (r + 1)).collect();
    assert!(c_va[3] + (64 << 20) <= 0x1_0000_0000, "the regions end at {:#x}", c_va[3] + (64 << 20));
    let mut unique = std::collections::HashSet::new();
    let mut note = |words: Vec<u32>, unique: &mut std::collections::HashSet<Vec<u32>>| {
        assert!(words.len() * 4 <= 0x2800, "{} bytes", words.len() * 4);
        unique.insert(words);
    };
    fpkernels::grid_for_matrix(D, D, [16, 16]).unwrap();
    for bits in [4u8, 2] {
        let layout = Layout { ticket_bits: bits };
        let (bw, levels) = (bags::bag_weights(&layout).unwrap(), bags::levels(&layout).unwrap());
        let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
        note(ticketbase::decode_bags(&layout, bags_va, wp_va, D * (D / bw), &codebook, 1024).unwrap().kernel.words, &mut unique);
        note(roads::decode(&layout, bags_va, plain_va, M, N, &codebook, 1024).unwrap().kernel.words, &mut unique);
        for c in &c_va {
            for sched in [Sched::Timed, Sched::Serial { delay: 15 }] {
                note(fpmatmul::build(&fpkernels::Matrices { a: wp_va, b: xm_va, c: *c, m: D, k: D, n: D }, [16, 16], &fpmatmul::Tuning { sched, accumulators: 4 }).unwrap().words, &mut unique);
            }
            let b = ticketmm::build(&layout, &ticketmm::Matrices { w: bags_va, x: xm_va, c: *c, m: D, k: D, n: D }, &codebook, [16, 16]).unwrap_or_else(|e| panic!("ticket matrix product, {bits} bits: {e}"));
            assert!(b.kernel.registers <= 255);
            std::println!("ticket matrix product, {bits}-bit: {} instructions, {} registers, {} for a bag", b.kernel.words.len() / 4, b.kernel.registers, ticketmm::bag_instructions(&layout));
            note(b.kernel.words, &mut unique);
        }
        for q in 0..8u64 {
            let p = Product { w: bags_va, x: x_va, y: y_va + q * 4 * M as u64, m: M, n: N };
            note(ticketmv::build(&layout, ticketmv::Way::Booth, &p, &codebook, 256, 4).unwrap().kernel.words, &mut unique);
            note(roads::plain(&Product { w: plain_va, ..p }, 256, 4).unwrap().kernel.words, &mut unique);
        }
    }
    let launches = 9 + 1 + 16 + 1 + 2 + 7 * 104u64;
    std::println!("{launches} launches, {} kernels with different code", unique.len() + 9 + 18);
    assert!((unique.len() as u64 + 40) * 0x2800 <= 400 * 4096);
    assert!(launches * 0x100 <= 300 * 4096 && launches * 16 <= 8 * 4096);
}
