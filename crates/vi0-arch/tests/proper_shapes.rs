// The kernels `vi0os card boot --proper` launches must build at the addresses the host
// program gives them and fit the code region, and the launch counts must fit the channel.
use vi0_arch::bags::{self, Layout};
use vi0_arch::ticketbase::{self, Product, WordRule};
use vi0_arch::{roads, ticketlut, ticketmv};

#[test]
fn the_card_s_proper_run_builds_and_fits() {
    const M: u32 = 65536;
    const N: u32 = 4096;
    const KERNELS: u64 = 8;
    let bags_va = 0x1fc0_3000u64;
    let plain_va = bags_va + (128 << 20);
    let x_va = plain_va + 4 * M as u64 * N as u64;
    let y_va = x_va + 4 * N as u64;
    let table_va = y_va + KERNELS * 4 * M as u64;
    assert!(table_va + 4 * 16 * N as u64 <= 0x1_0000_0000);
    let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
    let mut unique = std::collections::HashSet::new();
    let mut launches = 9 + 2u64;
    let mut note = |b: ticketbase::Built, unique: &mut std::collections::HashSet<Vec<u32>>| {
        assert!(b.kernel.words.len() * 4 <= 0x2800, "{} bytes", b.kernel.words.len() * 4);
        unique.insert(b.kernel.words);
    };
    note(ticketbase::fill_words(bags_va, 0, (128u32 << 20) / 4, &words, 1024).unwrap(), &mut unique);
    for bits in [4u8, 2] {
        let layout = Layout { ticket_bits: bits };
        let (bw, levels) = (bags::bag_weights(&layout).unwrap(), bags::levels(&layout).unwrap());
        let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
        let bag_count = M * (N / bw);
        assert_eq!(roads::bag_units(&layout, N).unwrap(), N / bw);
        note(ticketbase::decode_bags(&layout, bags_va, plain_va, bag_count, &codebook, 1024).unwrap(), &mut unique);
        note(roads::decode(&layout, bags_va, plain_va, M, N, &codebook, 1024).unwrap_or_else(|e| panic!("interleaved decode {bits}: {e}")), &mut unique);
        note(ticketlut::make_table(&layout, x_va, table_va, N, &codebook, 256).unwrap(), &mut unique);
        launches += 3;
        let mut ways = 0u64;
        for q in 0..KERNELS {
            let p = Product { w: bags_va, x: x_va, y: y_va + q * 4 * M as u64, m: M, n: N };
            let pl = Product { w: plain_va, ..p };
            note(ticketbase::plain(&pl, 256, 4).unwrap(), &mut unique);
            note(ticketmv::build(&layout, ticketmv::Way::Booth, &p, &codebook, 256, 4).unwrap(), &mut unique);
            note(ticketlut::build(&layout, &p, table_va, 256, 4).unwrap(), &mut unique);
            note(roads::plain(&pl, 256, 4).unwrap_or_else(|e| panic!("interleaved plain {bits}: {e}")), &mut unique);
            note(roads::booth(&layout, &p, &codebook, 256, 4).unwrap_or_else(|e| panic!("interleaved booth {bits}: {e}")), &mut unique);
            ways = 5;
            if bits == 2 {
                note(ticketmv::build(&layout, ticketmv::Way::Pocket, &p, &codebook, 256, 4).unwrap(), &mut unique);
                ways = 6;
            }
        }
        launches += ways * 3 * KERNELS;
        // The last unit of the last row is the last unit of the bags and of the plain weights.
        assert_eq!(roads::unit_index(M - 1, N / bw - 1, N / bw), bag_count as u64 - 1);
        assert_eq!(roads::unit_index(M - 1, N / 4 - 1, N / 4), M as u64 * (N as u64 / 4) - 1);
    }
    std::println!("{launches} launches, {} kernels with different code", unique.len() + 9);
    assert!(launches <= 500);
    assert!((unique.len() as u64 + 9 + 2) * 0x2800 <= 400 * 4096);
    assert!(launches * 0x100 <= 80 * 4096 && launches * 0x80 <= 16 * 4096 && 0x400 + 4 * launches <= 0x1000);
}
