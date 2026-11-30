//! Shared-memory wavefronts of the CCommander's tile shapes in the interpreter's trace (the bank
//! model of sim_sniper.rs: a 32-lane access in phases of 32 / words lanes, each phase as many
//! wavefronts as the most distinct words one of the 32 banks holds).
use std::collections::BTreeMap;
use vi0_arch::ccshape::{self, Shape};
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sim::{self, Sparse};

const A: u64 = 0x1_0000_0000;
const B: u64 = 0x1_1000_0000;
const C: u64 = 0x1_2000_0000;

fn v(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

#[test]
fn shared_waves() {
    for (what, wr, wc, knob) in [("20976 w2x16", 2u32, 16u32, 20976u32), ("20976 w4x8", 4, 8, 20976), ("20976 w4x8 swizzled", 4, 8, 20976 | 65536), ("20976 w2x16 swizzled", 2, 16, 20976 | 65536)] {
        let sh = Shape { knob, wr, wc, raster: 1, ..Shape::BANANADIAL };
        let mx = Matrices { a: A, b: B, c: C, m: sh.bm, k: sh.bk * 3, n: sh.bn };
        let built = ccshape::build(&mx, &sh).unwrap();
        let code = sm70sim::words_to_code(&built.words).unwrap();
        let mut mem = Sparse::new();
        mem.rule(mx.a, 4 * mx.m as u64 * mx.k as u64, Box::new(|i| v(i, 0x1111).to_bits()));
        mem.rule(mx.b, 4 * mx.k as u64 * mx.n as u64, Box::new(|i| v(i, 0x2222).to_bits()));
        mem.rule(mx.c, 4 * mx.m as u64 * mx.n as u64, Box::new(|_| 0));
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let (_, trace) = sm70sim::run_block_traced(&code, built.grid, built.block, [0, 0, 0], built.shared_bytes, &mut mem, &fma, 2_000_000_000).unwrap();
        let mut seen: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut warp_acc: BTreeMap<(u32, u32, u32), Vec<(u32, u8, bool)>> = BTreeMap::new();
        for x in &trace {
            let k = seen.entry((x.pc, x.thread)).or_insert(0);
            warp_acc.entry((x.pc, *k, x.thread / 32)).or_default().push((x.byte, x.words, x.store));
            *k += 1;
        }
        let (mut waves, mut least) = ([0u64; 2], [0u64; 2]);
        for lanes in warp_acc.values() {
            let st = lanes[0].2 as usize;
            let phase = 32 / lanes[0].1 as usize;
            for ph in lanes.chunks(phase) {
                let mut banks: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
                for &(byte, words, _) in ph {
                    for w in 0..words as u32 {
                        banks.entry((byte / 4 + w) % 32).or_default().insert(byte / 4 + w);
                    }
                }
                waves[st] += banks.values().map(|s| s.len() as u64).max().unwrap_or(0);
            }
            least[st] += (lanes.len() as u64).div_ceil(phase as u64);
        }
        println!("WAVES {what}: shared loads {} wavefronts for the least {}; stores {} for {}", waves[0], least[0], waves[1], least[1]);
    }
}
