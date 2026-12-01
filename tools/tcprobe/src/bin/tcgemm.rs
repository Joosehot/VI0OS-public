//! T4 (docs/TENSOR.md): our first INT8 matrix product, 8192 x 8192 x 8192, one modulus (256), on
//! NVIDIA's driver: vi0_arch::exacttc::gemm1 in a cubin of our packer.
//!
//! The inputs are the golden inputs' remainders mod 256 (value(i, salt) x 2^23, the int8 range
//! -128 .. 127): A row-major, B written transposed (Bt[n][k]). Checks before any timing:
//! - 4096 words of C against the CPU's int32 sums (the same places as tensorhost's 4096);
//! - a second launch: the whole C equal, word for word.
//! Then one launch alone between cudaProfilerStart/Stop (for ncu --profile-from-start off), and
//! with --seconds S, launches back to back until S seconds of GPU events, the mean over all.
use std::ffi::{c_void, CString};
use std::ptr::null_mut;
use vi0_arch::{cubin, exacttc};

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

/// The side: --n N (default 8192; 2026-12-01 for the release's 4096 and 16384 runs).
fn side() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let a: Vec<String> = std::env::args().collect();
        a.iter().position(|x| x == "--n").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8192)
    })
}

fn ok(r: i32, what: &str) {
    if r != 0 {
        eprintln!("tcgemm: {what} failed ({r})");
        std::process::exit(1);
    }
}

fn value(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

fn r256(v: f32) -> i8 {
    let x = (v as f64 * 8388608.0) as i64;
    let mut r = x.rem_euclid(256);
    if r >= 128 {
        r -= 256;
    }
    r as i8
}

/// cudaMalloc until the buffer does not cross a 4 GB line (the kernel adds to the low word only).
unsafe fn alloc(bytes: usize, what: &str) -> *mut c_void {
    for _ in 0..8 {
        let mut p = null_mut();
        ok(cudaMalloc(&mut p, bytes), what);
        if (p as u64 & 0xFFFF_FFFF) + bytes as u64 <= 1 << 32 {
            return p;
        }
    }
    eprintln!("tcgemm: no {what} buffer inside one 4 GB window in 8 tries");
    std::process::exit(1)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let seconds: f64 = opt("--seconds").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    // --launches N: N launches back to back after the checks (the fixes' quick measure).
    let launches: usize = opt("--launches").and_then(|v| v.parse().ok()).unwrap_or(0);
    let version: u32 = opt("--v").and_then(|v| v.parse().ok()).unwrap_or(1);
    let has = |f: &str| args.iter().any(|a| a == f);
    let num = |k: &str| opt(k).and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let o2 = exacttc::Opt2 { swizzle: has("--swizzle"), stages: num("--stages"), raster: num("--raster"), fragbuf: has("--fragbuf"), imma_delay: num("--imma-delay") as u8, spread: has("--spread"), prefetch: has("--prefetch"), l2: has("--l2"), midbar: has("--midbar"), pad: num("--pad"), light_stores: has("--light-stores"), xprefetch: has("--xprefetch"), jmajor: has("--jmajor"), spread_every: num("--spread-every"), pre_at: num("--pre-at"), serpentine: has("--serpentine"), reuse: has("--reuse"), s4: has("--s4"), stg64: has("--stg64"), store_ef: has("--store-ef"), epi_nops: num("--epi-nops"), serp_imma: has("--serp-imma"), midbar_at: num("--midbar-at"), spread_where: num("--spread-where"), early_sb: has("--early-sb"), ..Default::default() };
    let nn = (side() * side()) as usize;
    // --s4: INT4 (IMMA.16864.S4.S4), K = N int4 values = N / 2 bytes a row, low nibble first.
    // Values from value(i, salt): -8 .. 7, or with --int2 the INT2 values -2 .. 1.
    let (s4, int2) = (o2.s4, has("--int2"));
    let small = |v: f32| -> i8 {
        if int2 {
            ((v as f64 + 2.0).floor().clamp(0.0, 3.0)) as i8 - 2
        } else {
            ((v as f64 + 2.0) * 4.0).floor().clamp(0.0, 15.0) as i8 - 8
        }
    };
    let el = |v: f32| if s4 { small(v) } else { r256(v) };
    let ha: Vec<i8> = (0..side() * side()).map(|i| el(value(i, 0x1111))).collect();
    let mut hbt = vec![0i8; nn];
    for kk in 0..side() as usize {
        for j in 0..side() as usize {
            hbt[j * side() as usize + kk] = el(value((kk * side() as usize + j) as u64, 0x2222));
        }
    }
    let kb = if s4 { side() as usize / 2 } else { side() as usize };
    let pack = |v: &[i8]| -> Vec<u8> {
        if !s4 {
            return v.iter().map(|&x| x as u8).collect();
        }
        let mut p = vec![0u8; side() as usize * kb];
        for (i, &x) in v.iter().enumerate() {
            let (r, kk) = (i / side() as usize, i % side() as usize);
            p[r * kb + kk / 2] |= (x as u8 & 15) << (4 * (kk & 1));
        }
        p
    };
    let (pa, pbt) = (pack(&ha), pack(&hbt));
    let nb = side() as usize * kb;
    if s4 {
        let (lo, hi) = (ha.iter().chain(&hbt).min().unwrap(), ha.iter().chain(&hbt).max().unwrap());
        println!("tcgemm: INT4 product, A and B from value(i, salt) in {lo} .. {hi}{}, two a byte, B transposed; K = {} values", if int2 { " (INT2 values)" } else { "" }, side());
    } else {
        println!("tcgemm: A and B = the golden inputs' remainders mod 256 (int8), B transposed");
    }
    unsafe {
        let da = alloc(nb, "A");
        let db = alloc(nb, "Bt");
        let dc = alloc(nn * 4, "C");
        ok(cudaMemcpy(da, pa.as_ptr() as *const c_void, nb, 1), "copy A");
        ok(cudaMemcpy(db, pbt.as_ptr() as *const c_void, nb, 1), "copy Bt");
        let built = if version == 2 {
            exacttc::gemm2(da as u64, db as u64, dc as u64, side() as u32, side() as u32, kb as u32, o2)
        } else {
            exacttc::gemm1(da as u64, db as u64, dc as u64, side() as u32, side() as u32, side() as u32)
        };
        // Above 48 KB the shared memory is dynamic (given at launch, allowed first), as ncuhost.
        let need = if version == 2 { o2.shared_bytes() } else { 0 };
        let (shared, dynamic) = if need > 49152 { (0, need) } else { (need, 0) };
        println!("tcgemm: version {version}, {o2:?}");
        let g = built.unwrap_or_else(|e| {
            eprintln!("tcgemm: build: {e}");
            std::process::exit(1)
        });
        let k = cubin::Kernel { name: "tcgemm1", words: &g.words, registers: g.registers, shared_bytes: shared, threads: g.block, barriers: if version == 2 { 1 } else { 0 } };
        let image = cubin::pack(&k).unwrap_or_else(|e| {
            eprintln!("tcgemm: cubin: {e}");
            std::process::exit(1)
        });
        println!("tcgemm: {}, grid {:?}", cubin::describe(&k), g.grid);
        let (mut m, mut f) = (null_mut(), null_mut());
        ok(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void), "cuModuleLoadData");
        ok(cuModuleGetFunction(&mut f, m, CString::new("tcgemm1").unwrap().as_ptr()), "cuModuleGetFunction");
        if dynamic > 0 {
            ok(cuFuncSetAttribute(f, 9, 100), "cuFuncSetAttribute (carveout)");
            ok(cuFuncSetAttribute(f, 8, dynamic as i32), "cuFuncSetAttribute (dynamic shared memory)");
            println!("tcgemm: dynamic shared memory {dynamic} bytes");
        }
        let launch = |what: &str| ok(cuLaunchKernel(f, g.grid[0], g.grid[1], g.grid[2], g.block[0], g.block[1], g.block[2], dynamic, null_mut(), null_mut(), null_mut()), what);

        ok(cudaMemset(dc, 0xA5, nn * 4), "poison C");
        launch("the checking launch");
        ok(cudaDeviceSynchronize(), "the checking launch");
        let mut c1 = vec![0i32; nn];
        ok(cudaMemcpy(c1.as_mut_ptr() as *mut c_void, dc, nn * 4, 2), "C from the card");
        let mut places: Vec<u64> = vec![0, 1, side() - 1, side(), side() * side() / 2 + 7, side() * side() - 1];
        let mut seed = 0x9E37_79B9u32;
        while places.len() < 4096 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push((seed as u64 * 0x1_0001) % (side() * side()));
        }
        let mut bad = Vec::new();
        for &p in &places {
            let (row, col) = ((p / side()) as usize, (p % side()) as usize);
            let want: i64 = (0..side() as usize).map(|kk| ha[row * side() as usize + kk] as i64 * hbt[col * side() as usize + kk] as i64).sum();
            if c1[p as usize] as i64 != want {
                bad.push(format!("word {p} (row {row}, col {col}): card {}, CPU {want}", c1[p as usize]));
            }
        }
        if !bad.is_empty() {
            eprintln!("tcgemm: WRONG: {} of {} words; {}", bad.len(), places.len(), bad[..bad.len().min(4)].join("; "));
            std::process::exit(1);
        }
        println!("tcgemm: RIGHT, {} of {} checked words equal the CPU's int32 sums", places.len(), places.len());
        // --save-c FILE: the checking launch's whole C (int32, row-major, little-endian), for comparing
        // with other implementations by SHA-256.
        if let Some(path) = opt("--save-c") {
            let bytes: Vec<u8> = c1.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, &bytes).unwrap_or_else(|e| { eprintln!("tcgemm: {path}: {e}"); std::process::exit(1) });
            println!("tcgemm: C saved to {path} ({} bytes)", bytes.len());
        }
        ok(cudaMemset(dc, 0xA5, nn * 4), "poison C");
        launch("the second launch");
        ok(cudaDeviceSynchronize(), "the second launch");
        let mut c2 = vec![0i32; nn];
        ok(cudaMemcpy(c2.as_mut_ptr() as *mut c_void, dc, nn * 4, 2), "C from the card");
        let differ = c1.iter().zip(&c2).filter(|(a, b)| a != b).count();
        println!("tcgemm: a second launch differs in {differ} of {nn} words");
        if differ != 0 {
            std::process::exit(1);
        }
        drop((c1, c2));

        ok(cudaProfilerStart(), "cudaProfilerStart");
        launch("the measured launch");
        ok(cudaDeviceSynchronize(), "the measured launch");
        ok(cudaProfilerStop(), "cudaProfilerStop");
        println!("tcgemm: the measured launch done");
        if seconds > 0.0 || launches > 0 {
            let mut ev: Vec<*mut c_void> = vec![null_mut()];
            ok(cudaEventCreate(&mut ev[0]), "cudaEventCreate");
            ok(cudaEventRecord(ev[0], null_mut()), "cudaEventRecord");
            let mut done = 0usize;
            loop {
                let mut x = null_mut();
                ok(cudaEventCreate(&mut x), "cudaEventCreate");
                launch("a timed launch");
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
            let ops = 2.0 * (side() as f64).powi(3);
            println!("tcgemm: launch times (GPU events) median {:.4} ms, lowest {:.4}, highest {:.4}, all {n}; tera-ops at the median {:.4}", ms[n / 2], ms[0], ms[n - 1], ops / (ms[n / 2] * 1e-3) / 1e12);
            println!("tcgemm: all {n} launches in {total:.1} ms (GPU events, summed), mean {:.4} ms; tera-ops over all of them {:.4}", total / n as f64, ops * n as f64 / (total * 1e-3) / 1e12);
        }
    }
}
