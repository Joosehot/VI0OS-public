//! T6 (docs/TENSOR.md): the exact FP32 product, 8192^3, all our own kernels, on NVIDIA's driver:
//! vi0_arch::exact6::residues (A and B), 8 x vi0_arch::exacttc::gemm2 (the best of T5), and
//! vi0_arch::exact6::rebuild.
//!
//! The golden inputs (value(i, salt), the same as ncuhost's). Checks before any timing:
//! - 4096 words of C against the CPU's exact sums (i128 in the frame 2^-23 each side), rounded
//!   once to f32 (Rust's i128 to f32: nearest, ties to even), bit for bit;
//! - a second product: the whole C equal, word for word.
//! Then one product split in its stages (GPU events), one product alone between
//! cudaProfilerStart/Stop, and with --seconds S, products back to back until S seconds.
use std::ffi::{c_void, CString};
use std::ptr::null_mut;
use vi0_arch::{cubin, exact6, exacttc};

extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, size: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
    fn cudaMemset(p: *mut c_void, v: i32, size: usize) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaProfilerStart() -> i32;
    fn cudaProfilerStop() -> i32;
    fn cudaEventCreate(e: *mut *mut c_void) -> i32;
    fn cudaEventRecord(e: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaEventSynchronize(e: *mut c_void) -> i32;
    fn cudaEventQuery(e: *mut c_void) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> i32;
    fn cuModuleLoadData(m: *mut *mut c_void, image: *const c_void) -> i32;
    fn cuModuleGetFunction(f: *mut *mut c_void, m: *mut c_void, name: *const i8) -> i32;
    fn cuFuncSetAttribute(f: *mut c_void, attr: i32, value: i32) -> i32;
    fn cuLaunchKernel(f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void) -> i32;
}

const N: u64 = 8192;

fn ok(r: i32, what: &str) {
    if r != 0 {
        eprintln!("tcexact: {what} failed ({r})");
        std::process::exit(1);
    }
}

fn die(m: String) -> ! {
    eprintln!("tcexact: {m}");
    std::process::exit(1)
}

fn value(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

unsafe fn alloc(bytes: usize, what: &str) -> *mut c_void {
    for _ in 0..8 {
        let mut p = null_mut();
        ok(cudaMalloc(&mut p, bytes), what);
        if (p as u64 & 0xFFFF_FFFF) + bytes as u64 <= 1 << 32 {
            return p;
        }
    }
    die(format!("no {what} buffer inside one 4 GB window in 8 tries"))
}

struct K {
    f: *mut c_void,
    grid: [u32; 3],
    block: [u32; 3],
    dynamic: u32,
}

unsafe fn load(name: &str, g: &exacttc::Gemm1, shared: u32) -> K {
    let (st, dynamic) = if shared > 49152 { (0, shared) } else { (shared, 0) };
    let k = cubin::Kernel { name, words: &g.words, registers: g.registers, shared_bytes: st, threads: g.block, barriers: if shared > 0 { 1 } else { 0 } };
    let image = cubin::pack(&k).unwrap_or_else(|e| die(format!("cubin {name}: {e}")));
    if let Ok(dir) = std::env::var("TC_DUMP") {
        let _ = std::fs::write(format!("{dir}/{name}.cubin"), &image);
    }
    let (mut m, mut f) = (null_mut(), null_mut());
    ok(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void), "cuModuleLoadData");
    ok(cuModuleGetFunction(&mut f, m, CString::new(name).unwrap().as_ptr()), "cuModuleGetFunction");
    if dynamic > 0 {
        ok(cuFuncSetAttribute(f, 9, 100), "carveout");
        ok(cuFuncSetAttribute(f, 8, dynamic as i32), "dynamic shared memory");
    }
    K { f, grid: g.grid, block: g.block, dynamic }
}

unsafe fn go(k: &K, what: &str) {
    ok(cuLaunchKernel(k.f, k.grid[0], k.grid[1], k.grid[2], k.block[0], k.block[1], k.block[2], k.dynamic, null_mut(), null_mut(), null_mut()), what);
}

/// The exact sum rounded once, as f32 bits.
fn exact_word(row: u64, col: u64) -> u32 {
    let mut s: i128 = 0;
    for k in 0..N {
        let a = (value(row * N + k, 0x1111) as f64 * 8388608.0) as i128;
        let b = (value(k * N + col, 0x2222) as f64 * 8388608.0) as i128;
        s += a * b;
    }
    ((s as f32) * 2f32.powi(-46)).to_bits()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let seconds: f64 = opt("--seconds").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let launches: usize = opt("--launches").and_then(|v| v.parse().ok()).unwrap_or(0);
    let a_fixed = args.iter().any(|a| a == "--a-fixed");
    let nn = (N * N) as usize;
    let ha: Vec<f32> = (0..N * N).map(|i| value(i, 0x1111)).collect();
    let hb: Vec<f32> = (0..N * N).map(|i| value(i, 0x2222)).collect();
    println!("tcexact: the golden inputs; moduli {:?}", exact6::MODULI);
    let has = |f: &str| args.iter().any(|a| a == f);
    let o6 = exact6::Opt6 { timed: has("--timed"), wide: has("--wide"), prmt: has("--prmt"), vals32: has("--vals32") };
    println!("tcexact: {o6:?}");
    let o2 = exacttc::Opt2 { swizzle: true, stages: 4, raster: 16, imma_delay: 8, spread: true, prefetch: true, midbar: true, serpentine: !has("--no-serpentine"), reuse: has("--reuse"), ..Default::default() };
    let num = |k: &str| opt(k).and_then(|v| v.parse::<u32>().ok());
    let mut o2 = o2;
    if let Some(v) = num("--imma-delay") { o2.imma_delay = v as u8; }
    if let Some(v) = num("--raster") { o2.raster = v; }
    if let Some(v) = num("--spread-every") { o2.spread_every = v; }
    if let Some(v) = num("--pre-at") { o2.pre_at = v; }
    if has("--light-stores") { o2.light_stores = true; }
    if has("--timed-setup") { o2.timed_setup = true; }
    println!("tcexact: {o2:?}");
    unsafe {
        let da = alloc(nn * 4, "A");
        let db = alloc(nn * 4, "B");
        ok(cudaMemcpy(da, ha.as_ptr() as *const c_void, nn * 4, 1), "copy A");
        ok(cudaMemcpy(db, hb.as_ptr() as *const c_void, nn * 4, 1), "copy B");
        let mut ra = [0u64; 8];
        let mut rb = [0u64; 8];
        let mut cs = [0u64; 8];
        let oneshot = has("--oneshot");
        if oneshot {
            // T6 fix 6: the planes side by side, one launch for the 8 products.
            let (ba, bb, bc) = (alloc(8 * nn, "A planes") as u64, alloc(8 * nn, "Bt planes") as u64, alloc(8 * nn * 4, "sum planes") as u64);
            for t in 0..8 {
                ra[t] = ba + (t * nn) as u64;
                rb[t] = bb + (t * nn) as u64;
                cs[t] = bc + (t * nn * 4) as u64;
            }
        } else {
            for t in 0..8 {
                ra[t] = alloc(nn, "A plane") as u64;
                rb[t] = alloc(nn, "Bt plane") as u64;
                cs[t] = alloc(nn * 4, "sum plane") as u64;
            }
        }
        let out = alloc(nn * 4, "C");
        let n = N as u32;
        let res_a = load("tcres_a", &exact6::residues(da as u64, ra, n, false, o6).unwrap_or_else(|e| die(e)), 0);
        let res_b = if has("--bt-shared") {
            load("tcres_bt", &exact6::residues_bt_range(db as u64, rb, n, !has("--bt-serial"), opt("--bt-fence").and_then(|v| v.parse().ok()).unwrap_or(0), (opt("--bt-lo").and_then(|v| v.parse().ok()).unwrap_or(0), opt("--bt-hi").and_then(|v| v.parse().ok()).unwrap_or(0))).unwrap_or_else(|e| die(e)), exact6::RESIDUES_BT_SHARED)
        } else {
            load("tcres_b", &exact6::residues(db as u64, rb, n, true, o6).unwrap_or_else(|e| die(e)), 0)
        };
        let r8 = has("--r8"); // fix B1: byte planes (needs --oneshot)
        let r16 = has("--r16") || r8;
        let mut c16 = [0u64; 8];
        let mut tbl = 0u64;
        if r16 {
            // T6 fix 5: the reduced 16-bit planes side by side, and the epilogue's constants.
            if !oneshot {
                die("--r16 needs --oneshot".into());
            }
            let per = if r8 { nn } else { nn * 2 };
            let b16 = alloc(8 * per, "reduced planes") as u64;
            for t in 0..8 {
                c16[t] = b16 + (t * per) as u64;
            }
            let tv = exact6::reduce_table();
            tbl = alloc(tv.len() * 4, "table") as u64;
            ok(cudaMemcpy(tbl as *mut c_void, tv.as_ptr() as *const c_void, tv.len() * 4, 1), "copy the table");
        }
        let mut gem = Vec::new();
        if oneshot {
            let mut o = exacttc::Opt2 { planes: (8, nn as u64, nn as u64, 4 * nn as u64), ..o2 };
            if r16 {
                o.reduce16 = (c16[0], if r8 { nn as u64 } else { 2 * nn as u64 }, tbl);
                o.bytes = r8;
                o.dbg16 = has("--dbg16");
                o.serial16 = has("--serial16");
            }
            let g = exacttc::gemm2(ra[0], rb[0], cs[0], n, n, n, o).unwrap_or_else(|e| die(e));
            gem.push(load("tcgemm2", &g, o2.shared_bytes()));
        } else {
            for t in 0..8 {
                let g = exacttc::gemm2(ra[t], rb[t], cs[t], n, n, n, o2).unwrap_or_else(|e| die(e));
                gem.push(load("tcgemm2", &g, o2.shared_bytes()));
            }
        }
        let reb = if r8 {
            load("tcrebuild8", &exact6::rebuild8(c16, out as u64, n).unwrap_or_else(|e| die(e)), 0)
        } else if r16 {
            load("tcrebuild16", &exact6::rebuild16(c16, out as u64, n).unwrap_or_else(|e| die(e)), 0)
        } else {
            load("tcrebuild", &exact6::rebuild(cs, out as u64, n, o6).unwrap_or_else(|e| die(e)), 0)
        };
        // --dbg: the rebuild with its steps stored, one block only (words 0 .. 255), after the check run.
        let dbgbuf = if args.iter().any(|a| a == "--dbg") { Some(alloc(256 * 180, "debug") as u64) } else { None };
        let dbgk = dbgbuf.map(|d| {
            let mut k = load("tcrebuild_dbg", &exact6::rebuild_dbg(cs, out as u64, n, Some(d), o6).unwrap_or_else(|e| die(e)), 0);
            k.grid = [1, 1, 1];
            k
        });
        let whole = |marks: Option<&[*mut c_void; 4]>| {
            if let Some(e) = marks {
                ok(cudaEventRecord(e[0], null_mut()), "event");
            }
            if !a_fixed {
                go(&res_a, "residues A");
            }
            go(&res_b, "residues B");
            if let Some(e) = marks {
                ok(cudaEventRecord(e[1], null_mut()), "event");
            }
            for g in &gem {
                go(g, "an INT8 product");
            }
            if let Some(e) = marks {
                ok(cudaEventRecord(e[2], null_mut()), "event");
            }
            go(&reb, "rebuild");
            if let Some(e) = marks {
                ok(cudaEventRecord(e[3], null_mut()), "event");
            }
        };

        if a_fixed {
            // A fixed (weights): its remainders once, before everything (reported apart).
            go(&res_a, "residues A, once");
            ok(cudaDeviceSynchronize(), "residues A, once");
            println!("tcexact: A fixed: its remainders made once; each product makes only B's");
        }
        ok(cudaMemset(out, 0xA5, nn * 4), "poison C");
        whole(None);
        ok(cudaDeviceSynchronize(), "the checking product");
        let mut c1 = vec![0u32; nn];
        ok(cudaMemcpy(c1.as_mut_ptr() as *mut c_void, out, nn * 4, 2), "C from the card");
        if r16 && has("--dbg16") {
            for t in 0..8 {
                let mut v = vec![0u32; 7];
                ok(cudaMemcpy(v.as_mut_ptr() as *mut c_void, c16[t] as *const c_void, 28, 2), "dbg");
                println!("tcexact: dbg16 plane {t}: 1/p {} -p {} p {} p<<20 {:#x} m16384 {} R16 {:#x} R17 {:#x} (table at {tbl:#x})", f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2]), v[3], v[4], v[5], v[6]);
            }
            std::process::exit(0);
        }
        if r16 && has("--stages") {
            for (t, &m) in exact6::MODULI.iter().enumerate() {
                let mut v = vec![0u16; 16];
                ok(cudaMemcpy(v.as_mut_ptr() as *mut c_void, c16[t] as *const c_void, 32, 2), "16-bit plane");
                let line: Vec<String> = (0..16usize).map(|j| {
                    let s: i128 = (0..N as usize).map(|k| (ha[k] as f64 * 8388608.0) as i128 * (hb[k * N as usize + j] as f64 * 8388608.0) as i128).sum();
                    format!("{}{}", v[j], if (v[j] as i128 - s).rem_euclid(m as i128) == 0 { "" } else { "!" })
                }).collect();
                println!("tcexact: r16 plane {t} (p {m}), row 0 columns 0..15: {}", line.join(" "));
            }
        }
        if args.iter().any(|a| a == "--stages") && !r16 {
            // Stage by stage on a few places: the remainders, the int32 sums, the rebuild.
            let res = |x: f32, m: u32| -> i64 { let s = x as f64 * 8388608.0; let v = s as i64; let b = v.rem_euclid(m as i64); b };
            for (t, &m) in exact6::MODULI.iter().enumerate() {
                let mut pa = vec![0i8; 4096];
                ok(cudaMemcpy(pa.as_mut_ptr() as *mut c_void, ra[t] as *const c_void, 4096, 2), "A plane");
                let bad_a = (0..4096).filter(|&i| (pa[i] as i64 - res(ha[i], m)).rem_euclid(m as i64) != 0).count();
                let mut pb = vec![0i8; 4096];
                ok(cudaMemcpy(pb.as_mut_ptr() as *mut c_void, rb[t] as *const c_void, 4096, 2), "Bt plane");
                // Bt[0][k] for k < 4096 = B[k][0]
                let bad_b = (0..4096).filter(|&k| (pb[k] as i64 - res(hb[k * N as usize], m)).rem_euclid(m as i64) != 0).count();
                let mut c = vec![0i32; 16];
                ok(cudaMemcpy(c.as_mut_ptr() as *mut c_void, cs[t] as *const c_void, 64, 2), "sum plane");
                // C_t[0][j] = sum_k a(0,k) b(k,j) mod m
                let bad_c = (0..16usize).filter(|&j| {
                    let s: i128 = (0..N as usize).map(|k| (ha[k] as f64 * 8388608.0) as i128 * (hb[k * N as usize + j] as f64 * 8388608.0) as i128).sum();
                    (c[j] as i128 - s).rem_euclid(m as i128) != 0
                }).count();
                println!("tcexact: stage check, modulus {m}: A plane {bad_a} of 4096 bytes wrong, Bt plane {bad_b} of 4096, sums {bad_c} of 16 wrong mod {m}");
            }
        }
        let mut places: Vec<u64> = vec![0, 1, N - 1, N, N * N / 2 + 7, N * N - 1];
        let mut seed = 0x9E37_79B9u32;
        while places.len() < 4096 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push((seed as u64 * 0x1_0001) % (N * N));
        }
        if let (Some(d), Some(k)) = (dbgbuf, &dbgk) {
            go(k, "the debug rebuild");
            ok(cudaDeviceSynchronize(), "the debug rebuild");
            // word 0: the card's steps against the CPU's.
            let mut g = vec![0u32; 45];
            ok(cudaMemcpy(g.as_mut_ptr() as *mut c_void, d as *const c_void, 180, 2), "debug");
            let mut c0 = [0i32; 8];
            for t in 0..8 {
                ok(cudaMemcpy(&mut c0[t] as *mut i32 as *mut c_void, cs[t] as *const c_void, 4, 2), "sum");
            }
            let k = exact6::crt();
            let mut x: u64 = 0;
            for (t, &m) in exact6::MODULI.iter().enumerate() {
                let v = (c0[t] >> 12) * (4096 % m as i32) + (c0[t] & 0xFFF);
                let vf = v as f32;
                let q = vf.mul_add(1.0 / m as f32, 12582912.0) - 12582912.0;
                let rp = q.mul_add(-(m as f32), vf + m as f32);
                x = x.wrapping_add((rp as u64).wrapping_mul(k.e[t]));
                println!("dbg t {t}: c {} | v card {} cpu {} | vf card {} cpu {} | r' card {} cpu {} | X card {:#x}{:08x} cpu {:#x}", c0[t], g[5 * t] as i32, v, f32::from_bits(g[5 * t + 1]), vf, g[5 * t + 2], rp, g[5 * t + 4], g[5 * t + 3], x);
            }
            println!("dbg kacc {} k {} X {:#x}{:08x} word {:e}", f32::from_bits(g[40]), g[41] as i32, g[43], g[42], f32::from_bits(g[44]));
        }
        let mut bad = Vec::new();
        for &p in &places {
            let want = exact_word(p / N, p % N);
            if c1[p as usize] != want {
                bad.push(format!("word {p}: card {:e}, exact {:e}", f32::from_bits(c1[p as usize]), f32::from_bits(want)));
            }
        }
        if !bad.is_empty() {
            die(format!("WRONG: {} of {} words; {}", bad.len(), places.len(), bad[..bad.len().min(4)].join("; ")));
        }
        println!("tcexact: RIGHT, {} of {} checked words are the exact sum rounded once, bit for bit", places.len(), places.len());
        ok(cudaMemset(out, 0xA5, nn * 4), "poison C");
        whole(None);
        ok(cudaDeviceSynchronize(), "the second product");
        let mut c2 = vec![0u32; nn];
        ok(cudaMemcpy(c2.as_mut_ptr() as *mut c_void, out, nn * 4, 2), "C from the card");
        let differ = c1.iter().zip(&c2).filter(|(a, b)| a != b).count();
        println!("tcexact: a second product differs in {differ} of {nn} words");
        if differ != 0 {
            std::process::exit(1);
        }
        if let Some(path) = opt("--save-c") {
            let bytes: Vec<u8> = c1.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).unwrap_or_else(|e| die(format!("write {path}: {e}")));
            println!("tcexact: C saved to {path}");
        }
        drop((c1, c2));

        let mut e: [*mut c_void; 4] = [null_mut(); 4];
        for x in e.iter_mut() {
            ok(cudaEventCreate(x), "cudaEventCreate");
        }
        whole(Some(&e));
        ok(cudaEventSynchronize(e[3]), "sync");
        let el = |a: usize, b: usize| {
            let mut t = 0f32;
            ok(cudaEventElapsedTime(&mut t, e[a], e[b]), "elapsed");
            t as f64
        };
        let ops = 2.0 * (N as f64).powi(3);
        println!("tcexact: one product: remainders {:.4} ms, 8 INT8 products {:.4} ms, rebuild {:.4} ms, all {:.4} ms = {:.4} TFLOPS", el(0, 1), el(1, 2), el(2, 3), el(0, 3), ops / (el(0, 3) * 1e-3) / 1e12);
        ok(cudaProfilerStart(), "cudaProfilerStart");
        whole(None);
        ok(cudaDeviceSynchronize(), "the measured product");
        ok(cudaProfilerStop(), "cudaProfilerStop");
        println!("tcexact: the measured product done");
        if seconds > 0.0 || launches > 0 {
            let mut ev: Vec<*mut c_void> = vec![null_mut()];
            ok(cudaEventCreate(&mut ev[0]), "cudaEventCreate");
            ok(cudaEventRecord(ev[0], null_mut()), "cudaEventRecord");
            let mut done = 0usize;
            loop {
                let mut x = null_mut();
                ok(cudaEventCreate(&mut x), "cudaEventCreate");
                whole(None);
                ok(cudaEventRecord(x, null_mut()), "cudaEventRecord");
                ev.push(x);
                if launches > 0 {
                    if ev.len() > launches {
                        break;
                    }
                    continue;
                }
                let before = done;
                while done + 1 < ev.len() && cudaEventQuery(ev[done + 1]) == 0 {
                    done += 1;
                }
                if done > before {
                    let mut t = 0f32;
                    ok(cudaEventElapsedTime(&mut t, ev[0], ev[done]), "cudaEventElapsedTime");
                    if t as f64 >= seconds * 1e3 {
                        break;
                    }
                }
            }
            let n = ev.len() - 1;
            ok(cudaEventSynchronize(ev[n]), "cudaEventSynchronize");
            let mut ms: Vec<f64> = (0..n)
                .map(|i| {
                    let mut t = 0f32;
                    ok(cudaEventElapsedTime(&mut t, ev[i], ev[i + 1]), "elapsed");
                    t as f64
                })
                .collect();
            let total: f64 = ms.iter().sum();
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("tcexact: product times (GPU events) median {:.4} ms, lowest {:.4}, highest {:.4}, all {n}; TFLOPS at the median {:.4}", ms[n / 2], ms[0], ms[n - 1], ops / (ms[n / 2] * 1e-3) / 1e12);
            println!("tcexact: all {n} products in {total:.1} ms (GPU events, summed), mean {:.4} ms; TFLOPS over all of them {:.4}", total / n as f64, ops * n as f64 / (total * 1e-3) / 1e12);
        }
    }
}
