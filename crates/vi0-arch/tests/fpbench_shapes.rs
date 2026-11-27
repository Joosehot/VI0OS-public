// The shapes `vi0os card boot` launches for its speed measurements must build and fit the
// 2048-byte code slot the host program gives each kernel.
use vi0_arch::fpbench::{build, Sched, Shape};

#[test]
fn the_card_s_speed_shapes_build_and_fit_their_slot() {
    let add = [0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.375];
    let shapes = [
        (1u8, 16u32, Sched::Serial { delay: 15 }),
        (1, 16, Sched::Serial { delay: 1 }),
        (1, 16, Sched::Serial { delay: 4 }),
        (1, 16, Sched::Timed),
        (2, 16, Sched::Timed),
        (4, 16, Sched::Timed),
        (8, 16, Sched::Timed),
        (8, 16, Sched::Serial { delay: 1 }),
        (8, 64, Sched::Timed),
    ];
    for (chains, per_round, sched) in shapes {
        let shape = Shape { chains, per_round, rounds: 1000, mul: 0.999_999, add, out: 0x20_2040 };
        let kernel = build(&shape, sched).unwrap_or_else(|e| panic!("{chains} chains, {per_round} a round, {sched:?}: {e}"));
        assert!(kernel.words.len() * 4 <= 0x800, "{chains} chains, {per_round} a round: {} bytes", kernel.words.len() * 4);
        if sched == Sched::Timed && per_round == 16 && chains <= 2 {
            let code: Vec<[u32; 4]> = kernel.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
            for line in vi0_arch::sm70timed::describe(&code).unwrap() {
                std::println!("    {line}");
            }
        }
        std::println!("{chains} chains, {per_round} a round, {sched:?}: {} instructions, {} registers", kernel.words.len() / 4, kernel.registers);
    }
}
