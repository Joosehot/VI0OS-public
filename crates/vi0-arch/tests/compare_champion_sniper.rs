// THE CHAMPION AND THE SNIPER GUN SIDE BY SIDE: both inner loops listed from the built code, and
// what can be counted from the code alone (registers, banks, reuse, shared loads, scheduling,
// occupancy). Nothing here runs on the card. `cargo test --release -p vi0_arch --test
// compare_champion_sniper -- --nocapture` prints lines that begin LIST, STAT and DIFF.

use vi0_arch::fmaloop;
use vi0_arch::fpkernels::Matrices;
use vi0_arch::sm70sched;
use vi0_arch::sm70timed;
use vi0_arch::snipermm::{self, Config};
use vi0_arch::tilemm::Tile;

type Inst = [u32; 4];

fn code_of(words: &[u32]) -> Vec<Inst> {
    words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect()
}

fn width(c: &Inst) -> u32 {
    match c[2] >> 9 & 7 { 5 => 64, 6 => 128, _ => 32 }
}

fn name(c: &Inst) -> String {
    let op = c[0] & 0xFFF;
    let n = match op {
        0x223 => "FFMA", 0x221 => "FADD", 0x220 => "FMUL", 0x224 => "IMAD", 0x824 => "IMAD", 0x20c | 0x80c => "ISETP",
        0x202 | 0x802 => "MOV", 0x210 | 0x810 => "IADD3", 0x919 => "S2R", 0x805 => "CS2R", 0x947 => "BRA", 0x94D => "EXIT",
        0x918 => "NOP", 0xB1D => "BAR.SYNC", 0x981 => "LDG", 0x986 => "STG", 0x984 => "LDS", 0x988 => "STS",
        0x812 | 0x212 => "LOP3", 0x819 | 0x219 => "SHF", 0x207 => "SEL", 0x983 => "LDL", 0x987 => "STL",
        _ => return format!("op {op:#05x}"),
    };
    match op {
        0x981 | 0x984 => format!("{n}.{}", width(c)),
        0x986 | 0x988 => format!("{n}.32"),
        _ => n.to_string(),
    }
}

/// The backward branch's loop with the most multiply-adds: (first, the branch).
fn inner_loop(code: &[Inst]) -> (usize, usize) {
    let t = sm70timed::targets(code).unwrap();
    let mut best = (0, 0, 0);
    for (i, tg) in t.iter().enumerate() {
        if let Some(top) = *tg {
            if top <= i {
                let f = code[top..=i].iter().filter(|c| c[0] & 0xFFF == 0x223).count();
                if f > best.2 || (f == best.2 && i - top < best.1 - best.0) {
                    best = (top, i, f);
                }
            }
        }
    }
    (best.0, best.1)
}

/// The backward branch's loop that spans the most instructions (the sniper's tile loop).
fn outer_loop(code: &[Inst]) -> (usize, usize) {
    let t = sm70timed::targets(code).unwrap();
    let mut best = (0, 0);
    for (i, tg) in t.iter().enumerate() {
        if let Some(top) = *tg {
            if top <= i && i - top > best.1 - best.0 {
                best = (top, i);
            }
        }
    }
    best
}

fn line(code: &[Inst], j: usize) -> String {
    let c = &code[j];
    let u = sm70timed::uses(c).unwrap();
    let d = sm70sched::read(c[3]);
    let regs = |v: &[u8]| v.iter().map(|r| format!("R{r}")).collect::<Vec<_>>().join(",");
    let b = |x: Option<u8>| x.map_or("-".to_string(), |v| v.to_string());
    format!("{:05x} {:<9} w[{}] r[{}] | d{:<2} {} wr{} rd{} wait{:06b} reuse{:04b}", j * 16, name(c), regs(&u.writes), regs(&u.reads), d.delay, if d.yld { "Y" } else { "-" }, b(d.wr_bar), b(d.rd_bar), d.wait_mask, d.reuse_mask)
}

struct Stat {
    what: String,
    registers: u32,
    warps: u32,
    top: usize,
    len: usize,
    ffma: usize,
    other: Vec<(String, usize)>,
    delays: u32,
    yields: usize,
    three_same: usize,
    two_banked: usize,
    reuse: usize,
    lds: Vec<usize>,
    lds_lead: Vec<usize>,
    local: usize,
    regs_used: usize,
}

fn stat(what: &str, words: &[u32], registers: u32, shared: u32, threads: u32) -> (Stat, Vec<Inst>) {
    let code = code_of(words);
    let (top, bra) = inner_loop(&code);
    let body = &code[top..=bra];
    let (_, warps) = vi0_arch::gemvseg::occupancy(registers, shared, threads);
    let mut other: std::collections::BTreeMap<String, usize> = Default::default();
    let (mut three, mut two, mut reuse, mut delays, mut yields) = (0, 0, 0, 0u32, 0);
    let mut reused_prev = false;
    let mut lds = Vec::new();
    let mut lead = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    for (j, c) in body.iter().enumerate() {
        let d = sm70sched::read(c[3]);
        delays += d.delay as u32;
        yields += d.yld as usize;
        let u = sm70timed::uses(c).unwrap();
        used.extend(u.reads.iter().chain(&u.writes).copied().filter(|&r| r != 255));
        if c[0] & 0xFFF == 0x984 {
            lds.push(j);
            // How many instructions until the first one that reads what it loaded.
            let dst = (c[0] >> 16 & 0xFF) as u8;
            let n = (width(c) / 32) as u8;
            let first = (j + 1..body.len()).find(|&q| sm70timed::uses(&body[q]).unwrap().reads.iter().any(|&r| r >= dst && r < dst + n));
            lead.push(first.map_or(usize::MAX, |q| q - j));
        }
        if c[0] & 0xFFF != 0x223 {
            *other.entry(name(c)).or_insert(0) += 1;
            reused_prev = false;
            continue;
        }
        let (a, b, acc) = (c[0] >> 24 & 0xFF, c[1] & 0xFF, c[2] & 0xFF);
        if a % 2 == b % 2 && b % 2 == acc % 2 {
            three += 1;
        }
        let banked: Vec<u32> = if reused_prev { vec![b, acc] } else { vec![a, b, acc] };
        let banked: Vec<u32> = banked.into_iter().filter(|&r| r != 255).collect();
        if banked.iter().filter(|&&r| r % 2 == 0).count() >= 2 || banked.iter().filter(|&&r| r % 2 == 1).count() >= 2 {
            two += 1;
        }
        if d.reuse_mask != 0 {
            reuse += 1;
        }
        reused_prev = d.reuse_mask & 1 == 1;
    }
    let local = code.iter().filter(|c| matches!(c[0] & 0xFFF, 0x983 | 0x987 | 0x387 | 0x983)).count();
    let s = Stat {
        what: what.to_string(), registers, warps, top, len: body.len(), ffma: body.iter().filter(|c| c[0] & 0xFFF == 0x223).count(),
        other: other.into_iter().collect(), delays, yields, three_same: three, two_banked: two, reuse, lds, lds_lead: lead, local, regs_used: used.len(),
    };
    (s, code)
}

fn print_stat(s: &Stat) {
    println!("STAT {}: registers a thread {} (warps an SM, computed: {}); spills: {} local-memory instructions in the whole kernel", s.what, s.registers, s.warps, s.local);
    println!("STAT {}: inner loop at instruction {} (byte {:#x}, {} mod 128 bytes), {} instructions: {} FFMA ({:.1} %), others {}", s.what, s.top, s.top * 16, s.top * 16 % 128, s.len, s.ffma, 100.0 * s.ffma as f64 / s.len as f64, s.other.iter().map(|(n, c)| format!("{c} {n}")).collect::<Vec<_>>().join(", "));
    println!("STAT {}: registers named in the loop {}; FFMA all three sources in one bank (mod 2) {} / {}; two banked sources in one bank {} / {}; reuse flags {} / {}", s.what, s.regs_used, s.three_same, s.ffma, s.two_banked, s.ffma, s.reuse, s.ffma);
    println!("STAT {}: scheduling: delays summed over the loop {} cycles for {} instructions (one warp's least issue time a lap, {:.3} cycles an FFMA); yield bits {}", s.what, s.delays, s.len, s.delays as f64 / s.ffma.max(1) as f64, s.yields);
    if s.lds.is_empty() {
        println!("STAT {}: shared loads in the loop: none", s.what);
    } else {
        let gaps: Vec<usize> = s.lds.windows(2).map(|w| w[1] - w[0]).collect();
        println!("STAT {}: shared loads in the loop: {} at {:?}; gaps {:?}; instructions from each to its first reader {:?}", s.what, s.lds.len(), s.lds, gaps, s.lds_lead);
    }
}

fn champion(timed: bool) -> fmaloop::Shape {
    // bench_stable's champion: src/card.rs, `alone` (PER_THREAD 16384 multiply-adds a thread); run 53's timed one adds the timing.
    fmaloop::Shape { out: 0x2_0000_0000, grid: [512, 512], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 16384 / fmaloop::PER_ROUND, mul: 1.0, add: 1.0, tickets: None, timed: if timed { Some(0x3_0000_0000) } else { None }, trace: None }
}

#[test]
fn champion_and_sniper_side_by_side() {
    let cu = fmaloop::build(&champion(false)).unwrap();
    let ct = fmaloop::build(&champion(true)).unwrap();
    let bags = 0x1fc0_3000u64 + 8 * 4096;
    let x = bags + (128 << 20) + 6 * (64 << 20);
    let mx = Matrices { a: x + (256 << 20), b: x, c: x + 2 * (256 << 20), m: 8192, k: 8192, n: 8192 };
    let cfg = Config { tile: Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
    let sn = snipermm::build(&mx, &cfg).unwrap();
    let (s1, c1) = stat("CHAMPION (fmaloop, 4 chains)", &cu.words, cu.registers, cu.shared_bytes, 256);
    let (s2, c2) = stat("CHAMPION WITH TIMING (run 53)", &ct.words, ct.registers, ct.shared_bytes, 256);
    let (s3, c3) = stat("SNIPER GUN (snipermm, run 55's best)", &sn.words, sn.registers, sn.shared_bytes, 128);
    for s in [&s1, &s2, &s3] {
        print_stat(s);
    }
    // The champion's two loops: the same instructions?
    let b1: Vec<Inst> = c1[s1.top..s1.top + s1.len].to_vec();
    let b2: Vec<Inst> = c2[s2.top..s2.top + s2.len].to_vec();
    let differ: Vec<usize> = (0..b1.len().min(b2.len())).filter(|&j| b1[j] != b2[j]).collect();
    println!("DIFF champion untimed against timed: loop lengths {} and {}; instructions that differ (any bit, the branch's offset included) {:?}", b1.len(), b2.len(), differ);
    for &j in &differ {
        println!("DIFF   {j}: untimed {:08x} {:08x} {:08x} {:08x} | timed {:08x} {:08x} {:08x} {:08x}", b1[j][0], b1[j][1], b1[j][2], b1[j][3], b2[j][0], b2[j][1], b2[j][2], b2[j][3]);
    }
    println!("DIFF champion: kernel {} and {} instructions; registers {} and {}; warps an SM {} and {}; loop at byte {:#x} and {:#x}", c1.len(), c2.len(), s1.registers, s2.registers, s1.warps, s2.warps, s1.top * 16, s2.top * 16);
    // Listings: the champion's loop whole; the Sniper's group loop whole.
    for (s, c) in [(&s1, &c1), (&s2, &c2), (&s3, &c3)] {
        for j in s.top..s.top + s.len {
            println!("LIST {} | {}", s.what, line(c, j));
        }
    }
    // The global loads of the tile loop, without and with the pinned scoreboards: what each waits for.
    for (what, pin) in [("without pin", false), ("with pin", true)] {
        let b = snipermm::build(&mx, &Config { pin, ..cfg }).unwrap();
        let c = code_of(&b.words);
        let (ot, ob) = outer_loop(&c);
        for j in ot..=ob {
            if c[j][0] & 0xFFF == 0x981 || (j > ot && c[j - 1][0] & 0xFFF == 0x981 && c[j][0] & 0xFFF != 0x981) {
                println!("LDG SNIPER {what} | {}", line(&c, j));
            }
        }
    }
    // The Sniper's tile loop around the group loop: how much of it is multiply-adds.
    let (ot, ob) = outer_loop(&c3);
    let tile = &c3[ot..=ob];
    let f = tile.iter().filter(|c| c[0] & 0xFFF == 0x223).count();
    let mut kinds: std::collections::BTreeMap<String, usize> = Default::default();
    for c in tile {
        *kinds.entry(name(c)).or_insert(0) += 1;
    }
    let delays: u32 = tile.iter().map(|c| sm70sched::read(c[3]).delay as u32).sum();
    println!("STAT SNIPER tile loop: instructions {}..{} ({}), FFMA {} ({:.1} %), delays summed {} ({:.3} cycles an FFMA): {}", ot, ob, tile.len(), f, 100.0 * f as f64 / tile.len() as f64, delays, delays as f64 / f.max(1) as f64, kinds.iter().map(|(n, c)| format!("{c} {n}")).collect::<Vec<_>>().join(", "));
    for j in ot..=ob {
        if j < s3.top || j > s3.top + s3.len - 1 {
            println!("LIST SNIPER tile loop outside the group loop | {}", line(&c3, j));
        }
    }
}
