//! VO with its shell: `vi0os [--config vi0os.toml]`
//! Without a shell: `vi0os serve [--config vi0os.toml] [--naive]` (a live screen), or `--quiet` (nothing)
//! Swap-time benchmark: `vi0os swapbench [--config vi0os.toml] [--runs 3]`
//! Engine: `vi0os run <file.gguf> "<prompt>" [--max N]`, `vi0os inspect <file.gguf>`
//! Worker (started by the daemon): `vi0os worker --model F --ctx N --port P --name S`
mod api;
mod card;
mod config;
mod engine;
mod entropy;
mod gguf;
mod gpu;
mod metrics;
mod scheduler;
mod shell;
mod warm;
mod worker;

use config::Config;
use scheduler::{Scheduler, State};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const GB: f64 = (1u64 << 30) as f64;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let value = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    match args.first().map(String::as_str) {
        Some("card") => {
            if let Err(e) = card::run(&args[1..]) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("cubin") => {
            // vi0os cubin sniper|ccommander --a ADDR --b ADDR --c ADDR --out FILE: run 55's Sniper Gun or the
            // CCommander, 8192 x 8192 x 8192; vi0os cubin champion --c ADDR --out FILE: the 4-chain FMA loop,
            // 8192 x 8192 threads, 1024 rounds of 16. Each as a CUBIN for NVIDIA's driver (tools/ncuhost).
            let num = |f: &str| -> Option<u64> { value(f).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) };
            let which = args.get(1).map(String::as_str).unwrap_or("");
            let (Some(c), Some(out)) = (num("--c"), value("--out")) else {
                eprintln!("vi0os cubin sniper|ccommander --a HEX --b HEX --c HEX --out FILE, or vi0os cubin champion --c HEX --out FILE");
                std::process::exit(2);
            };
            let fail = |what: &str, e: String| -> ! { eprintln!("vi0os cubin: {what}: {e}"); std::process::exit(1) };
            // Shared memory the launch gives (dynamic, above the static), for --emr.
            let mut dynamic = 0u32;
            let (name, words, registers, shared, grid, block, barriers, what, expect) = match which {
                "ccommander" if args.iter().any(|a| a == "--shape" || a == "--bananadial" || a == "--golden") => {
                    // --shape BMxBNxBK [--thread TMxTN] [--warp WRxWC] [--raster N]: the tile-shape
                    // sweep (vi0_arch::ccshape), the champion's inner belt with all its fixes.
                    let (Some(a), Some(b)) = (num("--a"), num("--b")) else { eprintln!("vi0os cubin {which}: --a and --b are needed"); std::process::exit(2) };
                    // --n N: the side (default 8192; 2026-12-01 for the release's 4096 and 16384 runs).
                    let sz: u32 = value("--n").and_then(|v| v.parse().ok()).unwrap_or(8192);
                    let mx = vi0_arch::fpkernels::Matrices { a, b, c, m: sz, k: sz, n: sz };
                    let dims = |f: &str, d: &[u32]| -> Vec<u32> { value(f).map(|v| v.split('x').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| d.to_vec()) };
                    let (bs, ts, ws) = (dims("--shape", &[128, 128, 16]), dims("--thread", &[8, 8]), dims("--warp", &[0, 0]));
                    if bs.len() != 3 || ts.len() != 2 || ws.len() != 2 { eprintln!("vi0os cubin ccommander --shape BMxBNxBK --thread TMxTN --warp WRxWC"); std::process::exit(2) }
                    let tx = bs[1] / ts[1].max(1);
                    let (wr, wc) = if ws[0] == 0 { let wc = tx.min(32); (32 / wc, wc) } else { (ws[0], ws[1]) };
                    let raster: u32 = value("--raster").and_then(|v| v.parse().ok()).unwrap_or(8);
                    // --bananadial: the owner's name for the best setting (vi0_arch::ccshape::Shape::BANANADIAL).
                    let sh = if args.iter().any(|a| a == "--golden") { vi0_arch::ccshape::Shape::GOLDEN } else if args.iter().any(|a| a == "--bananadial") { vi0_arch::ccshape::Shape::BANANADIAL } else { vi0_arch::ccshape::Shape { bm: bs[0], bn: bs[1], bk: bs[2], tm: ts[0], tn: ts[1], wr, wc, raster, knob: value("--knob").and_then(|v| v.parse().ok()).unwrap_or(0) } };
                    let raster = sh.raster;
                    // --long: build from vi0_arch::cclong (the long-loop transplant) instead of ccshape.
                    let long = args.iter().any(|a| a == "--long");
                    let lsh = vi0_arch::cclong::Shape { bm: sh.bm, bn: sh.bn, bk: sh.bk, tm: sh.tm, tn: sh.tn, wr: sh.wr, wc: sh.wc, raster: sh.raster, knob: sh.knob };
                    // The description's numbers from the generator that builds it (cclong takes knob sets ccshape refuses).
                    let (pn, pg, pty, ptx) = if long {
                        let q = vi0_arch::cclong::plan(&lsh).unwrap_or_else(|e| fail(which, e.to_string()));
                        (q.n_a + q.n_b, q.g, q.ty, q.tx)
                    } else {
                        let q = vi0_arch::ccshape::plan(&sh).unwrap_or_else(|e| fail(which, e.to_string()));
                        (q.n_a + q.n_b, q.g, q.ty, q.tx)
                    };
                    let built = if long {
                        vi0_arch::cclong::build(&mx, &lsh).unwrap_or_else(|e| fail(which, e.to_string()))
                    } else {
                        vi0_arch::ccshape::build(&mx, &sh).unwrap_or_else(|e| fail(which, e.to_string()))
                    };
                    dynamic = built.shared_bytes;
                    let what = format!("kernel = CCommander, {}{}TILE SHAPE {} (ccshape: the inner belt with all the champion's fixes: every thread copies its {} chunks of tile t + 2 with LDGSTS among its FFMAs into 3 shared buffers, one whole-block barrier a tile; shared loads one step ahead, a by LDS.{}, pinned scoreboards, swirl with b reuse, a reuse, row ends against bank conflicts, stay, blocks in groups of {raster} rows, weak stores, L2 policies A evict_last B evict_first; {} x {} threads, {} registers, {} bytes of shared memory a block), knob {}, {sz} x {sz} x {sz}; A at {a:#x}, B at {b:#x}, C at {c:#x}", if args.iter().any(|a| a == "--golden") { "GOLDEN, " } else if args.iter().any(|a| a == "--bananadial") { "BANANADIAL, " } else { "" }, if long { "LONG-LOOP TRANSPLANT (cclong), " } else { "" }, sh.name(), pn, 32 * pg, pty, ptx, built.registers, built.shared_bytes, sh.knob);
                    ("ccommander", built.words, built.registers, 0, built.grid, built.block, built.barriers, what, None)
                }
                "ccommander" if args.iter().any(|a| a == "--emr") => {
                    // --emr: Every Man's Rights (vi0_arch::ccws), one producer warp with LDGSTS;
                    // --stages 2|4 (default 4), --named for step 2's named barriers.
                    let (Some(a), Some(b)) = (num("--a"), num("--b")) else { eprintln!("vi0os cubin {which}: --a and --b are needed"); std::process::exit(2) };
                    let mx = vi0_arch::fpkernels::Matrices { a, b, c, m: 8192, k: 8192, n: 8192 };
                    let stages: u32 = value("--stages").and_then(|v| v.parse().ok()).unwrap_or(4);
                    let named = args.iter().any(|a| a == "--named");
                    let persistent = if args.iter().any(|a| a == "--persistent") { Some(value("--blocks").and_then(|v| v.parse().ok()).unwrap_or(46)) } else { None };
                    let mbar = args.iter().any(|a| a == "--mbar");
                    let selfcopy = args.iter().any(|a| a == "--belt");
                    let ahead: u32 = value("--ahead").and_then(|v| v.parse().ok()).unwrap_or(1);
                    let spread = args.iter().any(|a| a == "--spread");
                    let prefetch = args.iter().any(|a| a == "--prefetch");
                    let stages = if selfcopy { if prefetch { 4 } else { 3 } } else { stages };
                    let raster: u32 = value("--raster").and_then(|v| v.parse().ok()).unwrap_or(8);
                    let banks = args.iter().any(|a| a == "--banks");
                    let l2 = args.iter().any(|a| a == "--l2");
                    let cfg = vi0_arch::ccws::Config { stages, named, mbar, raster, persistent, selfcopy, ahead, spread, prefetch, banks, l2 };
                    let built = vi0_arch::ccws::build(&mx, &cfg).unwrap_or_else(|e| fail(which, e.to_string()));
                    dynamic = built.shared_bytes;
                    let what = if selfcopy { format!("kernel = CCommander, THE INNER BELT (ccws: 8 warps of 16 x 16 threads, tile 8 x 8, block tile 128 x 128, depth 16, one lap a tile; no producer: every thread copies its 4 chunks of tile t + 2 with LDGSTS among its FFMAs into {stages} shared buffers, one whole-block barrier a tile{}; shared loads {ahead} step(s) ahead{}, pinned scoreboards, swirl with b reuse{}, a reuse, stay, banks, blocks in groups of {raster} rows, weak stores), 8192 x 8192 x 8192; A at {a:#x}, B at {b:#x}, C at {c:#x}", if prefetch { " (in step 12 of the tile before: THE TILE'S START FIXED, its first fragments loaded in steps 14 and 15)" } else { "" }, if spread { ", spread among the FFMAs" } else { ", before the FFMAs" }, if banks { " (ROW ENDS AGAINST BANK CONFLICTS)" } else { "" }) + if l2 { "; L2 POLICIES: A's copies evict_last, B's evict_first" } else { "" } } else { format!("kernel = CCommander, EVERY MAN'S RIGHTS (ccws: 8 computing warps of 16 x 16 threads, tile 8 x 8, block tile 128 x 128, depth 16, one lap a tile, + 1 producer warp copying with LDGSTS into {stages} shared buffers, {}; pinned shared-load scoreboards, swirl with b reuse, a reuse, stay, banks, blocks in groups of 8 rows, weak stores), 8192 x 8192 x 8192; A at {a:#x}, B at {b:#x}, C at {c:#x}", if mbar { "MBARRIERS (full: 32 producer lanes arrive when their copies landed; empty: lane 0 of each computing warp)" } else if named { "named barriers (full 1, empty 2)" } else { "one whole-block barrier a tile" }) + &match persistent { Some(n) => format!("; PERSISTENT: {n} blocks take the block tiles from a counter at C + 4 x 8192 x 8192"), None => String::new() } };
                    ("ccommander", built.words, built.registers, 0, built.grid, built.block, built.barriers, what, None)
                }
                "sniper" | "ccommander" => {
                    let (Some(a), Some(b)) = (num("--a"), num("--b")) else { eprintln!("vi0os cubin {which}: --a and --b are needed"); std::process::exit(2) };
                    let fixed = which == "ccommander";
                    let mx = vi0_arch::fpkernels::Matrices { a, b, c, m: 8192, k: 8192, n: 8192 };
                    let cfg = vi0_arch::snipermm::Config { tile: vi0_arch::tilemm::Tile { rows: 8, cols: 8 }, threads: if fixed { [16, 16] } else { [8, 16] }, depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: fixed, stay: fixed, stores: fixed, raster: if fixed { 8 } else { 0 }, shift_a: fixed, ports: fixed, stay_all: fixed, weak: fixed, frag2: false, unroll: false, ssb: false, registers_floor: 0, trace: None };
                    // --warps 12 or 16 (the CCommander only): the occupancy variants of 2026-11-28, two
                    // fragment sets; 12: tile 8 x 8, 8 x 16 threads (block tile 128 x 64, 3 blocks an SM);
                    // 16: tile 8 x 4, 32 x 16 threads (block tile 128 x 128, 512 threads). 8: as above.
                    // 4: the 12-warp kernel; one block an SM comes from the host's shared-memory
                    // carveout (ncuhost --carveout 32), not from the code.
                    let warps: u32 = value("--warps").and_then(|v| v.parse().ok()).unwrap_or(8);
                    let cfg = match (fixed, warps) {
                        (_, 8) => cfg,
                        (true, 12) | (true, 4) => vi0_arch::snipermm::Config { threads: [8, 16], frag2: true, ..cfg },
                        (true, 16) => vi0_arch::snipermm::Config { tile: vi0_arch::tilemm::Tile { rows: 8, cols: 4 }, threads: [32, 16], split: false, frag2: true, ..cfg },
                        _ => { eprintln!("vi0os cubin: --warps 4, 8, 12 or 16, and 4, 12 and 16 only for ccommander"); std::process::exit(2) }
                    };
                    // --unroll (the CCommander only): fix 12, one lap a tile.
                    let cfg = if fixed && args.iter().any(|a| a == "--unroll") { vi0_arch::snipermm::Config { unroll: true, ..cfg } } else { cfg };
                    // --ssb (the CCommander only): fix 13, the short-scoreboard waits.
                    let cfg = if fixed && args.iter().any(|a| a == "--ssb") { vi0_arch::snipermm::Config { ssb: true, ..cfg } } else { cfg };
                    let built = vi0_arch::snipermm::build(&mx, &cfg).unwrap_or_else(|e| fail(which, e.to_string()));
                    let (grid, block) = vi0_arch::snipermm::grid(&mx, &cfg).unwrap();
                    let what = format!("kernel = {} (snipermm: {} warps an SM, tile {} x {}, {} threads, depth 16, groups of 8, 2 stages, pad 4, {}interleaved loads, banks, reuse, pinned scoreboards{}{}), 8192 x 8192 x 8192; A at {a:#x}, B at {b:#x}, C at {c:#x}", if fixed { "CCommander" } else { "the Sniper Gun of run 55" }, warps, cfg.tile.rows, cfg.tile.cols, format!("{} x {} (block tile {} x {}){}", cfg.threads[0], cfg.threads[1], cfg.threads[1] * cfg.tile.rows as u32, cfg.threads[0] * cfg.tile.cols as u32, if cfg.frag2 { ", two fragment sets" } else { "" }), if cfg.split { "split columns, " } else { "" }, format!("{}{}", if fixed && cfg.unroll { ", ONE LAP A TILE (fix 12)" } else { "" }, if fixed && cfg.ssb { ", SHORT-SCOREBOARD WAITS GONE (fix 13)" } else { "" }), if fixed { ", free VRAM loads, stay, B stored as STS.128, blocks in groups of 8 rows, A's second half shifted 8 words, swirl with b reuse, stay everywhere in the groups, weak global accesses" } else { "" });
                    (if fixed { "ccommander" } else { "sniper_gun" }, built.words, built.registers, built.shared_bytes, grid, block, 1, what, None)
                }
                "champion" if args.iter().any(|a| a == "--replay") => {
                    // --replay [--knob K]: the champion's first two steps of FFMAs (its words) in a
                    // register-only loop, the probes' layout (vi0_arch::bankprobe::build_replay).
                    let knob: u32 = value("--knob").and_then(|v| v.parse().ok()).unwrap_or(20976);
                    // --replay-mode M: 0 as the champion, 1 no reuse, 2 only a's reuse, 3 only b's.
                    let mode: u32 = value("--replay-mode").and_then(|v| v.parse().ok()).unwrap_or(0);
                    let built = vi0_arch::bankprobe::build_replay_mode(c, if mode == 10 { 4 } else { 32 }, knob, mode).unwrap_or_else(|e| fail(which, e.to_string()));
                    // Modes 5 / 6 load shared word 0: a little dynamic shared memory.
                    if mode >= 5 { dynamic = 1024; }
                    let want = vi0_arch::bankprobe::expected_replay(32);
                    let what = format!("kernel = REPLAY PROBE (mode {mode}) of ccshape 128x256x16 knob {knob}: its first 256 FFMAs (two steps) with its scheduling words, no loads, 32 rounds; 8192 x 8192 threads; each thread stores one accumulator at C + 4 x (its index); C at {c:#x}");
                    ("champion", built.words, built.registers, 0, [512, 512, 1], [16, 16, 1], 0, what, Some(want))
                }
                "champion" if args.iter().any(|a| a == "--bankprobe") => {
                    // --bankprobe N: the dispatch probe (vi0_arch::bankprobe), the champion's layout
                    // and checked word; pattern N of bankprobe::PATTERNS.
                    let n: usize = value("--bankprobe").and_then(|v| v.parse().ok()).unwrap_or(99);
                    let Some(pat) = vi0_arch::bankprobe::PATTERNS.get(n) else { eprintln!("vi0os cubin champion --bankprobe 0..{}", vi0_arch::bankprobe::PATTERNS.len() - 1); std::process::exit(2) };
                    // --probe-len F: F FFMAs a round (the loop-size probe), 65536 / F rounds.
                    let per: u32 = value("--probe-len").and_then(|v| v.parse().ok()).unwrap_or(64);
                    if per == 0 || 65536 % per != 0 || per % 16 != 0 { eprintln!("vi0os cubin champion --probe-len F: F divides 65536, a multiple of 16"); std::process::exit(2) }
                    let rounds = 65536 / per;
                    // --probe-stay: bit 109 on the loop's instructions, as ptxas and the champion.
                    let stay = args.iter().any(|a| a == "--probe-stay");
                    // --probe-warps1: blocks of 128 threads with all the dynamic shared memory, one a
                    // SM: one warp a scheduler.
                    let w1 = args.iter().any(|a| a == "--probe-warps1");
                    // --probe-data: matmul-like values in a and b instead of 1.0 (the clock question).
                    let pdata = args.iter().any(|a| a == "--probe-data");
                    // --probe-wide: 128 accumulators (the champion's count and place) instead of 16 chains.
                    let wide = args.iter().any(|a| a == "--probe-wide");
                    if wide && (w1 || pdata) { eprintln!("vi0os cubin champion --probe-wide: not with --probe-warps1 / --probe-data"); std::process::exit(2) }
                    let rowsp = args.iter().any(|a| a == "--probe-rows");
                    let built = if rowsp { vi0_arch::bankprobe::build_rows(c, rounds, per, stay) } else if wide { vi0_arch::bankprobe::build_wide(c, rounds, per, stay) } else { vi0_arch::bankprobe::build_full(pat, c, rounds, per, stay, if w1 { 128 } else { 256 }, pdata) }.unwrap_or_else(|e| fail(which, e.to_string()));
                    if w1 { dynamic = vi0_arch::ccshape::MAX_SHARED; }
                    let want = if wide || rowsp { vi0_arch::bankprobe::expected_wide(rounds, per) } else if pdata { vi0_arch::bankprobe::expected_data(rounds, per, &|a: f32, b: f32, c: f32| a.mul_add(b, c)) } else { vi0_arch::bankprobe::expected_len(rounds, per) };
                    let what = format!("kernel = BANK PROBE {n} ({pat:?}): 8192 x 8192 threads, {rounds} rounds of {per} FFMAs on {} (loop about {} bytes){}; each thread stores chain 0 at C + 4 x (its index); C at {c:#x}", if rowsp { "128 ACCUMULATORS IN 8 ROWS, a CHANGES EVERY 16 (--probe-rows)" } else if wide { "128 ACCUMULATORS (--probe-wide)" } else { "16 chains" }, 16 * per, if stay { ", STAY bit set" } else { "" });
                    ("champion", built.words, built.registers, 0, if w1 { [512, 1024, 1] } else { [512, 512, 1] }, if w1 { [16, 8, 1] } else { [16, 16, 1] }, 0, if w1 { format!("{what}; ONE WARP A SCHEDULER (128 threads a block, {} bytes of dynamic shared memory)", vi0_arch::ccshape::MAX_SHARED) } else { what }, Some(want))
                }
                "champion" => {
                    let shape = vi0_arch::fmaloop::Shape { out: c, grid: [512, 512], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 1024, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None };
                    let built = vi0_arch::fmaloop::build(&shape).unwrap_or_else(|e| fail(which, e.to_string()));
                    let want = vi0_arch::fmaloop::expected(&shape, &|a: f32, b: f32, c: f32| a.mul_add(b, c));
                    let what = format!("kernel = the champion, the 4-chain FMA loop (fmaloop), 8192 x 8192 threads, 1024 rounds of 16; each thread stores one word at C + 4 x (its index); C at {c:#x}");
                    ("champion", built.words, built.registers, built.shared_bytes, [512, 512, 1], [16, 16, 1], 0, what, Some(want))
                }
                _ => {
                    eprintln!("vi0os cubin: sniper, ccommander or champion");
                    std::process::exit(2);
                }
            };
            let k = vi0_arch::cubin::Kernel { name, words: &words, registers, shared_bytes: shared, threads: block, barriers };
            let bytes = vi0_arch::cubin::pack(&k).unwrap_or_else(|e| fail(which, e.to_string()));
            if let Err(e) = std::fs::write(&out, &bytes) {
                fail(&out, e.to_string());
            }
            println!("{what}");
            println!("{}", vi0_arch::cubin::describe(&k));
            println!("launch: {name} grid {} {} {} block {} {} {} no parameters{}", grid[0], grid[1], grid[2], block[0], block[1], block[2], if dynamic > 0 { format!(" dynamic shared {dynamic}") } else { String::new() });
            if let Some(w) = expect {
                println!("expect: {w:#010x}");
            }
            println!("wrote {} bytes to {out}", bytes.len());
            return;
        }
        Some("inspect") => return inspect(args.get(1).map(PathBuf::from).unwrap_or_default()),
        Some("profile") => {
            if let Err(e) = engine::profile::run(&PathBuf::from(args.get(1).cloned().unwrap_or_default())) {
                eprintln!("vi0os profile: {e}");
            }
            return;
        }
        Some("entropy") => {
            let file = PathBuf::from(args.get(1).cloned().unwrap_or_default());
            let done = match value("--dump") {
                Some(dir) => entropy::dump(&file, &PathBuf::from(dir)),
                None => entropy::run(&file),
            };
            if let Err(e) = done {
                eprintln!("vi0os entropy: {e}");
            }
            return;
        }
        Some("check") => {
            let file = PathBuf::from(args.get(1).cloned().unwrap_or_default());
            match engine::check(&file) {
                Ok(true) => return,
                Ok(false) => std::process::exit(1),
                Err(e) => {
                    eprintln!("vi0os check: {e}");
                    std::process::exit(2);
                }
            }
        }
        Some("run") => {
            let max = value("--max").and_then(|v| v.parse().ok()).unwrap_or(64);
            let file = PathBuf::from(args.get(1).cloned().unwrap_or_default());
            return run(&file, args.get(2).map_or("Hello!", String::as_str), max);
        }
        Some("worker") => {
            let model = PathBuf::from(value("--model").unwrap_or_default());
            let ctx = value("--ctx").and_then(|v| v.parse().ok()).unwrap_or(4096);
            let port = value("--port").and_then(|v| v.parse().ok()).unwrap_or(0);
            return engine::server::main(&model, ctx, port, value("--name").unwrap_or_else(|| "model".into()));
        }
        _ => {}
    }
    let path = PathBuf::from(value("--config").unwrap_or_else(|| "vi0os.toml".into()));
    let mut cfg = match Config::load(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("vi0os: {e}");
            std::process::exit(2);
        }
    };
    cfg.naive |= flag("--naive");
    let logs = path.parent().unwrap_or(std::path::Path::new(".")).join("logs");
    let _ = std::fs::create_dir_all(&logs);
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let first = args.first().map(String::as_str);
    let headless = flag("--quiet") || matches!(first, Some("serve" | "swapbench"));
    if headless && cfg.models.is_empty() {
        eprintln!("vi0os: {} has no [[model]] entries", path.display());
        std::process::exit(2);
    }
    if first == Some("swapbench") {
        let runs = value("--runs").and_then(|r| r.parse().ok()).unwrap_or(3);
        rt.block_on(swapbench(cfg, logs, runs));
    } else if headless {
        rt.block_on(serve(cfg, logs, flag("--quiet")));
    } else {
        rt.block_on(boot(cfg, path, logs));
        // The workers are in a job object that ends with this process.
        std::process::exit(0);
    }
}

/// VO as a person meets it: the scheduler and the API start, and the shell takes the console.
async fn boot(cfg: Config, config: PathBuf, logs: PathBuf) {
    let listen = cfg.listen.clone();
    let listener = match tokio::net::TcpListener::bind(&listen).await {
        Ok(l) => l,
        Err(e) => {
            match e.kind() {
                std::io::ErrorKind::AddrInUse => eprintln!("VO cannot start: another program already has the address {listen}. Is VO running already?"),
                _ => eprintln!("VO cannot start: it cannot listen on {listen}: {e}"),
            }
            eprintln!("`listen` in {} sets the address.", config.display());
            std::process::exit(2);
        }
    };
    let log = std::fs::OpenOptions::new().create(true).append(true).open(logs.join("vi0os.log")).ok();
    let metrics = Arc::new(metrics::Metrics::new(cfg.models.len(), log));
    let names = Arc::new(RwLock::new(cfg.models.iter().map(|m| m.name.clone()).collect::<Vec<_>>()));
    let sched = Scheduler::start(cfg, metrics.clone(), logs.clone());
    let app = Arc::new(api::App { sched: sched.clone(), names: names.clone(), metrics: metrics.clone(), http: api::client() });
    metrics.event(format!("listening on http://{listen}"));
    tokio::spawn(async move {
        let service = api::router(app).into_make_service_with_connect_info::<std::net::SocketAddr>();
        if let Err(e) = axum::serve(listener, service).await {
            eprintln!("vi0os: the API stopped: {e}");
        }
    });
    shell::Shell { sched, metrics, names, http: api::client(), listen, config, logs }.run().await;
}

/// `vi0os run <file.gguf> "<prompt>" [--max N]`: one greedy chat answer on the engine, with timings.
fn run(file: &std::path::Path, prompt: &str, max: usize) {
    let t = Instant::now();
    let gpu = match engine::Gpu::open(0) {
        Ok(g) => g,
        Err(e) => return eprintln!("vi0os run: {e}"),
    };
    let init = t.elapsed().as_secs_f64();
    let model = match engine::Model::load(file, 4096, gpu) {
        Ok(m) => m,
        Err(e) => return eprintln!("vi0os run: {e}"),
    };
    let load = t.elapsed().as_secs_f64();
    eprintln!("[GPU init + kernels {init:.2}s, weights {:.2}s]", load - init);
    let text = model.chat_prompt(&[("user".into(), prompt.into())]);
    let tokens = model.encode(&text);
    let params = engine::Params { max_tokens: max, temperature: 0.0, top_p: 1.0, seed: 1 };
    let t = Instant::now();
    let mut first = None;
    let mut out = std::io::stdout();
    let result = model.generate(&tokens, &params, |piece| {
        first.get_or_insert(t.elapsed().as_secs_f64());
        let _ = out.write_all(piece.as_bytes());
        let _ = out.flush();
        true
    });
    let total = t.elapsed().as_secs_f64();
    match result {
        Ok((n, finish)) => {
            let ttft = first.unwrap_or(total);
            println!(
                "\n\n[{:?}: load {load:.2}s · {} prompt tokens, first token after {ttft:.2}s · {n} tokens ({finish}), {:.1} tok/s decode]",
                model.hp.arch,
                tokens.len(),
                n.saturating_sub(1) as f64 / (total - ttft).max(1e-9)
            );
        }
        Err(e) => eprintln!("\nvi0os run: {e}"),
    }
}

/// `vi0os inspect <file.gguf>`: architecture, shape metadata and tensor types.
fn inspect(path: PathBuf) {
    let g = match gguf::Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => return eprintln!("{e}"),
    };
    let arch = g.arch().to_string();
    println!("{}: arch {arch}, {} tensors", path.display(), g.tensors.len());
    let mut keys: Vec<_> = g.meta.iter().filter(|(k, _)| !k.starts_with("tokenizer.ggml.") || k.ends_with("model") || k.ends_with("pre")).collect();
    keys.sort_by(|a, b| a.0.cmp(b.0));
    for (k, v) in keys {
        let text = match v {
            gguf::Value::Arr(a) => format!("[{} items]", a.len()),
            gguf::Value::S(s) if s.len() > 80 => format!("{:?}…", &s[..80]),
            v => format!("{v:?}"),
        };
        println!("  {k} = {text}");
    }
    let mut by: std::collections::BTreeMap<String, (usize, u64)> = Default::default();
    for (name, t) in &g.tensors {
        let kind = name.split('.').filter(|p| p.parse::<u32>().is_err() && *p != "blk").collect::<Vec<_>>().join(".");
        let e = by.entry(format!("{kind} {:?}", t.dtype)).or_default();
        e.0 += 1;
        e.1 += t.bytes;
    }
    for (k, (n, b)) in by {
        println!("  {k:<32} x{n:<3} {:.1} MB", b as f64 / 1e6);
    }
}

async fn serve(cfg: Config, logs: PathBuf, quiet: bool) {
    let log = std::fs::OpenOptions::new().create(true).append(true).open(logs.join("vi0os.log")).ok();
    let metrics = Arc::new(metrics::Metrics::new(cfg.models.len(), log));
    let names = Arc::new(RwLock::new(cfg.models.iter().map(|m| m.name.clone()).collect()));
    let listen = cfg.listen.clone();
    let sched = Scheduler::start(cfg, metrics.clone(), logs);
    let app = Arc::new(api::App { sched: sched.clone(), names, metrics: metrics.clone(), http: api::client() });
    let listener = match tokio::net::TcpListener::bind(&listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("vi0os: cannot listen on {listen}: {e}");
            std::process::exit(2);
        }
    };
    metrics.event(format!("listening on http://{listen}"));
    if !quiet {
        tokio::spawn(screen(sched, metrics));
    }
    let service = api::router(app).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    if let Err(e) = axum::serve(listener, service).with_graceful_shutdown(shutdown).await {
        eprintln!("vi0os: server error: {e}");
    }
}

/// Live metrics in the terminal, redrawn once a second.
async fn screen(sched: scheduler::Handle, metrics: Arc<metrics::Metrics>) {
    let tty = std::io::stdout().is_terminal();
    if tty {
        enable_ansi();
    }
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    let mut n = 0u64;
    loop {
        tick.tick().await;
        n += 1;
        let Some(state) = sched.snapshot().await else { continue };
        let report = metrics.report();
        let mut out = std::io::stdout().lock();
        if tty {
            let _ = write!(out, "\x1b[H\x1b[J{}", render(&state, &report));
        } else if n % 5 == 0 {
            let _ = writeln!(out, "{}", render(&state, &report).lines().next().unwrap_or(""));
        }
        let _ = out.flush();
    }
}

fn ms(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| if v >= 10_000.0 { format!("{:.1}s", v / 1e3) } else { format!("{v:.0}ms") })
}

fn render(s: &State, r: &metrics::Report) -> String {
    let mut o = String::new();
    let (used, total) = s.vram.map_or((0.0, 0.0), |v| (v.used as f64 / GB, v.total as f64 / GB));
    let bar_n = if total > 0.0 { (used / total * 20.0).round() as usize } else { 0 };
    o += &format!(
        "VI0OS {} · {} · VRAM {used:.1}/{total:.1} GB [{}{}] budget {:.1} · RAM tier {:.1}/{:.1} GB · queue {} · up {:.0}s\n\n",
        if s.naive { "(naive baseline)" } else { "" },
        s.gpu,
        "█".repeat(bar_n.min(20)),
        "░".repeat(20 - bar_n.min(20)),
        s.vram_budget as f64 / GB,
        s.ram_pinned as f64 / GB,
        s.ram_budget as f64 / GB,
        s.queued,
        r.uptime_s
    );
    o += &format!(
        "{:<13} {:<5} {:<9} {:>7} {:>5} {:>6} {:>7} {:>6} {:>8} {:>8} {:>8} {:>8} {:>6}\n",
        "model", "tier", "state", "VRAM GB", "run", "queued", "rate/s", "keep", "disk→GPU", "RAM→GPU", "TTFT p50", "lat p95", "reqs"
    );
    for (m, mr) in s.models.iter().zip(&r.models) {
        o += &format!(
            "{:<13} {:<5} {:<9} {:>6.2}{} {:>5} {:>6} {:>7.3} {:>6.2} {:>8} {:>8} {:>8} {:>8} {:>6}\n",
            m.name,
            m.tier,
            m.state,
            m.footprint as f64 / GB,
            if m.measured { " " } else { "~" },
            format!("{}/{}", m.inflight, m.slots),
            m.queued,
            m.rate,
            m.keep,
            ms(m.load_disk_s.map(|s| s * 1e3)),
            ms(m.load_ram_s.map(|s| s * 1e3)),
            ms(mr.ttft.p50_ms),
            ms(mr.latency.p95_ms),
            if mr.errors > 0 { format!("{}!{}", mr.requests, mr.errors) } else { mr.requests.to_string() },
        );
    }
    o += &format!(
        "\nall requests: TTFT p50 {} p95 {} · latency p50 {} p95 {}   (~ = VRAM estimated, not yet measured)\n\n",
        ms(r.ttft.p50_ms),
        ms(r.ttft.p95_ms),
        ms(r.latency.p50_ms),
        ms(r.latency.p95_ms)
    );
    for e in &r.events {
        o += e;
        o += "\n";
    }
    o
}

#[cfg(windows)]
fn enable_ansi() {
    use windows_sys::Win32::System::Console::*;
    unsafe {
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        let mut mode = 0;
        if GetConsoleMode(h, &mut mode) != 0 {
            SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
}

#[cfg(not(windows))]
fn enable_ansi() {}

/// Measures every model's swap times per tier: disk→RAM (pinning), disk→VRAM,
/// RAM→VRAM, and evict. Median of `runs`.
async fn swapbench(cfg: Config, logs: PathBuf, runs: usize) {
    println!("swapbench: {runs} runs each, median shown (seconds)\n");
    let largest = cfg.models.iter().filter_map(|m| std::fs::metadata(&m.path).ok()).map(|md| md.len()).max();
    warm::reserve(largest.unwrap_or(0));
    println!("| model | file GB | disk→RAM | disk→VRAM | RAM→VRAM | evict |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (i, m) in cfg.models.iter().enumerate() {
        let gb = std::fs::metadata(&m.path).map(|md| md.len() as f64 / GB).unwrap_or(0.0);
        // pin, disk→VRAM, RAM→VRAM, evict
        let mut t: [Vec<f64>; 4] = Default::default();
        for _ in 0..runs {
            if let Err(e) = warm::purge(&m.path) {
                eprintln!("{e}");
            }
            match load_once(&cfg, i, &logs).await {
                Ok((load, evict)) => {
                    t[1].push(load);
                    t[3].push(evict);
                }
                Err(e) => eprintln!("{}: {e}", m.name),
            }
            let _ = warm::purge(&m.path);
            let start = Instant::now();
            let pinned = match warm::pin(&m.path) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    continue;
                }
            };
            t[0].push(start.elapsed().as_secs_f64());
            if !pinned.locked {
                eprintln!("{}: pages touched but not locked", m.name);
            }
            match load_once(&cfg, i, &logs).await {
                Ok((load, evict)) => {
                    t[2].push(load);
                    t[3].push(evict);
                }
                Err(e) => eprintln!("{}: {e}", m.name),
            }
            drop(pinned);
        }
        let med = |v: &mut Vec<f64>| {
            if v.is_empty() {
                return "-".to_string();
            }
            v.sort_by(f64::total_cmp);
            format!("{:.2}", v[v.len() / 2])
        };
        let disk_gbps = t[0].first().map(|s| gb / s).unwrap_or(0.0);
        println!(
            "| {} | {gb:.2} | {} ({disk_gbps:.1} GB/s) | {} | {} | {} |",
            m.name,
            med(&mut t[0]),
            med(&mut t[1]),
            med(&mut t[2]),
            med(&mut t[3])
        );
    }
}

/// One worker life: spawn until ready, then kill until exit. Returns (load s, evict s).
async fn load_once(cfg: &Config, i: usize, logs: &std::path::Path) -> Result<(f64, f64), String> {
    use worker::WorkerEvent;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let spec = worker::Spec { model: cfg.models[i].clone(), log: logs.join(format!("{}.swapbench.log", cfg.models[i].name)) };
    let kill = worker::start(spec, i, 0, tx);
    let took = match rx.recv().await {
        Some((_, _, WorkerEvent::Ready { took, .. })) => took.as_secs_f64(),
        Some((_, _, WorkerEvent::Failed { reason })) => return Err(reason),
        _ => return Err("worker vanished".into()),
    };
    let _ = kill.send(());
    match rx.recv().await {
        Some((_, _, WorkerEvent::Exited { killed: Some(k), .. })) => Ok((took, k.as_secs_f64())),
        _ => Ok((took, f64::NAN)),
    }
}