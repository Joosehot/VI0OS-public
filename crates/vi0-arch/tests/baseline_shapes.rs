// The kernels `vi0os card boot` launches for the matrix-product baseline must build, at the
// addresses the host program gives them, and fit the 2048-byte code slot of each.
use vi0_arch::fpbench::Sched;
use vi0_arch::{fpfill, fpkernels, fpmatmul};

#[test]
fn the_card_s_baseline_kernels_build_and_fit_their_slot() {
    let rule_a = fpfill::Rule { first: 0x3F00_0000, step: 4, wrap: 1 << 20 };
    let rule_b = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
    fpfill::check_rule(&rule_a).unwrap();
    fpfill::check_rule(&rule_b).unwrap();
    let tunings = [(Sched::Timed, 1u8), (Sched::Timed, 2), (Sched::Timed, 4), (Sched::Serial { delay: 15 }, 1), (Sched::Serial { delay: 4 }, 1), (Sched::Serial { delay: 4 }, 4)];
    let mut va = 0x1000_3000u64; // after the three pages of launch commands
    let mut launches = 9; // the kernels before the baseline
    for size in [1024u32, 2048, 4096] {
        let bytes = (size as u64 * size as u64 * 4).div_ceil(4096) * 4096;
        let (a, b, c) = (va, va + bytes, va + 2 * bytes);
        va += 3 * bytes;
        for (base, rule) in [(a, rule_a), (b, rule_b)] {
            let runs = fpfill::runs(size as u64 * size as u64, &rule);
            assert_eq!(runs.iter().map(|r| r.1 as u64).sum::<u64>(), size as u64 * size as u64);
            for (first, count) in runs {
                let kernel = fpfill::fill(base + 4 * first, count, &rule, 1024, Sched::Serial { delay: 15 }).unwrap_or_else(|e| panic!("fill {size} at {first}: {e}"));
                fpfill::grid_for_fill(count, 1024).unwrap();
                assert!(kernel.words.len() * 4 <= 0x800);
                launches += 1;
            }
        }
        let mx = fpkernels::Matrices { a, b, c, m: size, k: size, n: size };
        for (sched, accumulators) in tunings {
            let kernel = fpmatmul::build(&mx, [16, 16], &fpmatmul::Tuning { sched, accumulators }).unwrap_or_else(|e| panic!("matmul {size}, {sched:?}, {accumulators}: {e}"));
            fpkernels::grid_for_matrix(size, size, [16, 16]).unwrap();
            assert!(kernel.words.len() * 4 <= 0x800, "{} bytes", kernel.words.len() * 4);
            std::println!("matmul {size}, {sched:?}, {accumulators} accumulators: {} instructions, {} registers", kernel.words.len() / 4, kernel.registers);
            launches += 1;
        }
    }
    assert!(va <= 0x1_0000_0000, "the matrices end at {va:#x}");
    assert!(launches <= 80, "{launches} launches");
    std::println!("{launches} launches; the matrices end at {va:#x}");
    // One element by the host's check, to see it runs: C[0][0] of the 1024 product.
    let c00 = fpmatmul::element(&|i| f32::from_bits(fpfill::value(&rule_a, i)), &|i| f32::from_bits(fpfill::value(&rule_b, i)), 1024, 1024, 0, 0, 1, &|x, y, z| x.mul_add(y, z));
    assert!(c00.is_finite() && c00 > 100.0 && c00 < 400.0, "{c00}");
}
