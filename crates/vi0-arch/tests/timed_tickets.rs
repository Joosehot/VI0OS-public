// NAK's real scheduling must take the ticket matrix product: every instruction known, no delay
// it cannot express, and the float product's schedule unchanged by the new decoding.
use vi0_arch::bags::{self, Layout};
use vi0_arch::fpbench::Sched;
use vi0_arch::{fpkernels, fpmatmul, sm70sched, sm70timed, ticketmm};

fn insts(words: &[u32]) -> Vec<[u32; 4]> { words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect() }

#[test]
fn the_ticket_matrix_product_schedules_by_the_real_rule() {
    for bits in [4u8, 2] {
        let layout = Layout { ticket_bits: bits };
        let codebook = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).unwrap());
        let mx = ticketmm::Matrices { w: 0x1800_0000, x: 0x2000_0000, c: 0x4000_0000, m: 4096, k: 4096, n: 4096 };
        let built = ticketmm::build(&layout, &mx, &codebook, [16, 16]).unwrap();
        let mut code = insts(&built.kernel.words);
        let deps = sm70timed::schedule(&code).unwrap_or_else(|e| panic!("{bits}-bit: {e}"));
        assert_eq!(deps.len(), code.len());
        sm70timed::apply(&mut code).unwrap();
        // The bag loop's body, as scheduled: print the first bag's start for a look.
        if bits == 4 {
            for line in sm70timed::describe(&code).unwrap().iter().skip(28).take(16) {
                std::println!("{line}");
            }
        }
        let total: u32 = code.iter().map(|i| sm70sched::read(i[3]).delay as u32).sum();
        std::println!("{bits}-bit ticket matrix product: {} instructions, delays add up to {total} cycles (serial rule: {})", code.len(), 15 * code.len());
    }
    // The float product's real schedule is what it was: the new decoding claims none of its instructions wrongly.
    let k = fpmatmul::build(&fpkernels::Matrices { a: 0x1800_0000, b: 0x2000_0000, c: 0x4000_0000, m: 4096, k: 4096, n: 4096 }, [16, 16], &fpmatmul::Tuning { sched: Sched::Timed, accumulators: 4 }).unwrap();
    let mut again = insts(&k.words);
    sm70timed::apply(&mut again).unwrap();
    assert_eq!(again.concat(), k.words);
}
