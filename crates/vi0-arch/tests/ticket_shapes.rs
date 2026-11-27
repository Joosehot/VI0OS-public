// The kernels `vi0os card boot --tickets` launches must build at the addresses the host program
// gives them, fit the 10240-byte code slot of each, and the host's checks must run.
use vi0_arch::bags::{self, Layout};
use vi0_arch::ticketbase::{self, Product, WordRule};
use vi0_arch::{fpfill, ticketlut, ticketmv};

#[test]
fn the_card_s_ticket_kernels_build_and_fit_their_slot() {
    const M: u32 = 65536;
    const N: u32 = 4096;
    let bags_va = 0x1fc0_3000u64;
    let plain_va = bags_va + (128 << 20);
    let x_va = plain_va + 4 * M as u64 * N as u64;
    let y_va = x_va + 4 * N as u64;
    let table_va = y_va + 4 * M as u64;
    assert!(table_va + 4 * 16 * N as u64 <= 0x1_0000_0000);
    let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
    let x_rule = fpfill::Rule { first: 0x3F00_0000, step: 4, wrap: 1 << 20 };
    let xs: Vec<f32> = (0..N as u64).map(|j| f32::from_bits(fpfill::value(&x_rule, j))).collect();
    let mut launches = 9 + 5 + 1;
    let fits = |what: &str, b: &ticketbase::Built| {
        assert!(b.kernel.words.len() * 4 <= 0x2800, "{what}: {} bytes", b.kernel.words.len() * 4);
        assert!(b.kernel.registers <= 255, "{what}: {} registers", b.kernel.registers);
        std::println!("{what}: {} instructions, {} registers, {} bytes of shared memory", b.kernel.words.len() / 4, b.kernel.registers, b.shared_bytes);
    };
    let bag_words = (128u64 << 20) / 4;
    fits("the bags", &ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).unwrap());
    ticketbase::grid(bag_words as u32, 1024).unwrap();
    launches += 1;
    for bits in [4u8, 2] {
        let layout = Layout { ticket_bits: bits };
        let (bw, levels, row_words) = (bags::bag_weights(&layout).unwrap(), bags::levels(&layout).unwrap(), bags::row_words(&layout, N).unwrap());
        let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
        let bag_count = M * (N / bw);
        assert!(bag_count as u64 * 4 <= bag_words);
        let product = Product { w: bags_va, x: x_va, y: y_va, m: M, n: N };
        fits("decode", &ticketbase::decode_bags(&layout, bags_va, plain_va, bag_count, &codebook, 1024).unwrap_or_else(|e| panic!("decode {bits}: {e}")));
        ticketbase::grid(bag_count, 1024).unwrap();
        fits("plain", &ticketbase::plain(&Product { w: plain_va, ..product }, 256, 4).unwrap_or_else(|e| panic!("plain {bits}: {e}")));
        fits("booth", &ticketmv::build(&layout, ticketmv::Way::Booth, &product, &codebook, 256, 4).unwrap_or_else(|e| panic!("booth {bits}: {e}")));
        launches += 3;
        if bits == 2 {
            fits("pocket", &ticketmv::build(&layout, ticketmv::Way::Pocket, &product, &codebook, 256, 4).unwrap_or_else(|e| panic!("pocket: {e}")));
            launches += 1;
        }
        fits("table", &ticketlut::make_table(&layout, x_va, table_va, N, &codebook, 256).unwrap_or_else(|e| panic!("table {bits}: {e}")));
        fits("lookup", &ticketlut::build(&layout, &product, table_va, 256, 4).unwrap_or_else(|e| panic!("lookup {bits}: {e}")));
        launches += 2;
        ticketbase::grid(M, 256).unwrap();
        ticketbase::grid(N, 256).unwrap();
        // The host's checks for one row, and that the two orders agree to within rounding.
        let row = 4097u64;
        let rb: Vec<u32> = (0..row_words as u64).map(|k| ticketbase::word(&words, row * row_words as u64 + k)).collect();
        let fused = bags::row_sum(&layout, &rb, N, &codebook, &xs, 4, &|a, b, c| a.mul_add(b, c)).unwrap();
        let looked = ticketlut::row_sum(&layout, &rb, N, &codebook, &xs, 4, &|a, b| a * b, &|a, b| a + b);
        assert!(fused.is_finite() && looked.is_finite() && (fused - looked).abs() <= 1e-2 * fused.abs().max(1.0), "{fused} {looked}");
        std::println!("{bits}-bit: row {row} gives {fused:e} fused, {looked:e} by lookups");
    }
    assert!(launches as u64 * 0x2800 <= 80 * 4096, "{launches} launches");
    std::println!("{launches} launches");
}
