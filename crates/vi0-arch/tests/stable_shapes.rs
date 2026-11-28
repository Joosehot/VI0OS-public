// Every kernel `vi0os card boot --bench-stable` launches must build off the card, at the
// addresses the host program gives it, and fit a code slot.
use vi0_arch::bags::{self, Layout};
use vi0_arch::fpbench::Sched;
use vi0_arch::{fmaloop, fpkernels, fpmatmul, sm70timed, ticketmm};

const SLOT: usize = 0x2800;

fn tickets() -> fmaloop::Tickets {
    let mut codebook = [0f32; 16];
    for (v, value) in codebook.iter_mut().enumerate() {
        *value = 2f32.powi(v as i32 - 8);
    }
    fmaloop::Tickets { bag: [0xC4D3_E2F1, 0x8897_A6B5, 0, 0], codebook }
}

#[test]
fn the_card_s_stable_benchmark_builds() {
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let small = bags + (128 << 20);
    let large = small + 6 * (64 << 20);
    for (d, x, bytes) in [(4096u32, small, 64u64 << 20), (8192, large, 256 << 20)] {
        let (wp, c) = (x + bytes, x + 2 * bytes);
        assert!(c + bytes <= 0x1_0000_0000);
        let mats = fpkernels::Matrices { a: wp, b: x, c, m: d, k: d, n: d };
        assert!(fpkernels::matmul(&mats, [32, 8]).unwrap().words.len() * 4 <= SLOT);
        assert!(fpmatmul::build(&mats, [16, 16], &fpmatmul::Tuning { sched: Sched::Timed, accumulators: 4 }).unwrap().words.len() * 4 <= SLOT);
        for bits in [2u8, 4] {
            let layout = Layout { ticket_bits: bits };
            let codebook = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).unwrap());
            let b = ticketmm::build(&layout, &ticketmm::Matrices { w: bags, x, c, m: d, k: d, n: d }, &codebook, [16, 16]).unwrap_or_else(|e| panic!("gladiator {bits}-bit at {d}: {e}"));
            let mut code: Vec<[u32; 4]> = b.kernel.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
            sm70timed::apply(&mut code).unwrap();
            assert!(code.len() * 16 <= SLOT);
            assert!(d as u64 * 4 * bags::row_words(&layout, d).unwrap() as u64 <= 128 << 20);
        }
        fpkernels::grid_for_matrix(d, d, [32, 8]).unwrap();
        fpkernels::grid_for_matrix(d, d, [16, 16]).unwrap();
        let rounds = ((1u64 << 36) / (d as u64 * d as u64)) as u32;
        for (chains, with) in [(1u8, None), (4, None), (1, Some(tickets()))] {
            let shape = fmaloop::Shape { out: c, grid: [d / 16, d / 16], block: [16, 16], chains, per_round: 16, registers_floor: 0, rounds, mul: 1.0, add: 1.0, tickets: with, timed: None, trace: None };
            let built = fmaloop::build(&shape).unwrap_or_else(|e| panic!("loop of {chains} chains at {d}: {e}"));
            assert!(built.words.len() * 4 <= SLOT);
            assert_eq!(fmaloop::threads(&shape), d as u64 * d as u64);
            assert_eq!(fmaloop::operations(&shape), 1 << 41);
            // A thread that leaves its loop a round early, or after one round, stores another word.
            let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
            let whole = fmaloop::expected(&shape, &fma);
            assert_ne!(whole, fmaloop::expected(&fmaloop::Shape { rounds: rounds - 1, ..shape }, &fma));
            assert_ne!(whole, fmaloop::expected(&fmaloop::Shape { rounds: 1, ..shape }, &fma));
            assert!(f32::from_bits(whole).is_finite());
        }
    }
}

#[test]
fn the_loop_s_tickets_are_all_used_and_come_in_pairs() {
    let t = tickets();
    let shape = fmaloop::Shape { out: 0x1000_0000, grid: [1, 1], block: [16, 16], chains: 1, per_round: 16, registers_floor: 0, rounds: 1, mul: 1.0, add: 1.0, tickets: Some(t), timed: None, trace: None };
    for i in (0..16).step_by(2) {
        assert_eq!(fmaloop::multiplier(&shape, i) * fmaloop::multiplier(&shape, i + 1), 1.0);
    }
    let mut seen: Vec<u32> = (0..16).map(|i| fmaloop::multiplier(&shape, i).to_bits()).collect();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 15);
}
