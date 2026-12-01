//! cuBLAS SGEMM at 8192 x 8192 x 8192, for the champion's measurement (rule 9 of CLAUDE.md).
//!
//! The same inputs as ncuhost (value(i, 0x1111) for A, value(i, 0x2222) for B, row-major) and
//! the same 64 checked words. cuBLAS sums in its own order, so the check is not bit for bit:
//! each word must be within 1e-4 * sum |a_j b_j| of the exact (f64) dot product; the largest
//! error is printed. Launch 1 checks; C is poisoned; launch 2 is the one ncu profiles
//! (--kernel-id ...:2, as scripts/occupancy.ps1 does for VO's kernels). CUBLAS_DEFAULT_MATH:
//! SGEMM without TF32 (the ncu report's kernel name shows what ran). cuBLAS is closed source:
//! measured against, never opened.
use std::ffi::c_void;

extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, size: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
    fn cudaMemset(p: *mut c_void, v: i32, size: usize) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cublasCreate_v2(h: *mut *mut c_void) -> i32;
    fn cublasSetMathMode(h: *mut c_void, mode: i32) -> i32;
    fn cudaEventCreate(e: *mut *mut c_void) -> i32;
    fn cudaEventRecord(e: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaEventSynchronize(e: *mut c_void) -> i32;
    fn cudaEventQuery(e: *mut c_void) -> i32;
    fn cudaProfilerStart() -> i32;
    fn cudaProfilerStop() -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> i32;
    fn cublasSgemm_v2(h: *mut c_void, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: *const f32, a: *const c_void, lda: i32, b: *const c_void, ldb: i32, beta: *const f32, c: *mut c_void, ldc: i32) -> i32;
}

/// The side: --n N (default 8192; 2026-12-01 for the release's 4096 and 16384 runs).
fn side() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let a: Vec<String> = std::env::args().collect();
        a.iter().position(|x| x == "--n").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8192)
    })
}

fn value(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

fn ok(r: i32, what: &str) {
    if r != 0 {
        eprintln!("cublashost: {what} failed ({r})");
        std::process::exit(1);
    }
}

fn main() {
    // --fill ones: A and B all 1.0 (as ncuhost --fill ones); --launches N: N more launches back to
    // back after the measured one, each between two GPU events, and the mean over all of them
    // (as ncuhost's "teraflops over all of them"), for the one-minute sustained test.
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let ones = opt("--fill").as_deref() == Some("ones");
    let launches: usize = opt("--launches").and_then(|v| v.parse().ok()).unwrap_or(0);
    let ha: Vec<f32> = (0..side() * side()).map(|i| if ones { 1.0 } else { value(i, 0x1111) }).collect();
    let hb: Vec<f32> = (0..side() * side()).map(|i| if ones { 1.0 } else { value(i, 0x2222) }).collect();
    if ones {
        println!("cublashost: A and B are all 1.0 (--fill ones)");
    }
    let size = (side() * side() * 4) as usize;
    let (mut da, mut db, mut dc) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
    unsafe {
        ok(cudaMalloc(&mut da, size), "cudaMalloc A");
        ok(cudaMalloc(&mut db, size), "cudaMalloc B");
        ok(cudaMalloc(&mut dc, size), "cudaMalloc C");
        ok(cudaMemcpy(da, ha.as_ptr() as *const c_void, size, 1), "copy A");
        ok(cudaMemcpy(db, hb.as_ptr() as *const c_void, size, 1), "copy B");
        let mut h = std::ptr::null_mut();
        ok(cublasCreate_v2(&mut h), "cublasCreate");
        ok(cublasSetMathMode(h, 0), "cublasSetMathMode DEFAULT");
        let (one, zero) = (1.0f32, 0.0f32);
        let n = side() as i32;
        // Row-major C = A B is column-major C^T = B^T A^T: sgemm(N, N, n, m, k, B, A).
        let sgemm = |what: &str| {
            ok(cublasSgemm_v2(h, 0, 0, n, n, n, &one, db, n, da, n, &zero, dc, n), what);
            ok(cudaDeviceSynchronize(), what);
        };
        ok(cudaMemset(dc, 0xFF, size), "poison C");
        sgemm("the checking launch");
        let mut places: Vec<u64> = vec![0, 1, side() - 1, side(), side() * side() / 2 + 7, side() * side() - 1];
        let mut seed = 0x9E37_79B9u32;
        // --check N: how many words are checked (default 64).
        let checks: usize = opt("--check").and_then(|v| v.parse().ok()).unwrap_or(64);
        while places.len() < checks {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push((seed as u64 * 0x1_0001) % (side() * side()));
        }
        let (mut worst, mut bad, mut chain_same) = (0f64, Vec::new(), 0usize);
        for &p in &places {
            let mut got = 0f32;
            ok(cudaMemcpy(&mut got as *mut f32 as *mut c_void, (dc as *const u8).add(4 * p as usize) as *const c_void, 4, 2), "C from the card");
            let (row, col) = (p / side(), p % side());
            let (mut exact, mut scale, mut acc) = (0f64, 0f64, 0f32);
            for j in 0..side() {
                let (x, y) = (ha[(row * side() + j) as usize], hb[(j * side() + col) as usize]);
                let t = x as f64 * y as f64;
                exact += t;
                scale += t.abs();
                acc = x.mul_add(y, acc);
            }
            // The FMA chain k = 0 .. K-1 (GOLDEN's order): is cuBLAS's word bit for bit the same?
            chain_same += (got.to_bits() == acc.to_bits()) as usize;
            let err = (got as f64 - exact).abs() / scale;
            worst = worst.max(err);
            if !got.is_finite() || err > 1e-4 {
                bad.push(format!("word {p}: {got}, exact {exact}"));
            }
        }
        if !bad.is_empty() {
            eprintln!("cublashost: cuBLAS SGEMM is WRONG ({} of {}): {}", bad.len(), places.len(), bad[..bad.len().min(4)].join("; "));
            std::process::exit(1);
        }
        println!("cublashost: cuBLAS SGEMM ({0} x {0} x {0}): RIGHT, {1} of {1} words within 1e-4 of the exact sum (largest error {worst:.3e} of sum |a b|); bit for bit equal to the FMA chain (GOLDEN's order) in {chain_same} of {1}", side(), places.len());
        ok(cudaMemset(dc, 0xFF, size), "poison C");
        // The measured launch alone between cudaProfilerStart/Stop (ncu --profile-from-start off).
        ok(cudaProfilerStart(), "cudaProfilerStart");
        sgemm("the measured launch");
        ok(cudaProfilerStop(), "cudaProfilerStop");
        println!("cublashost: the measured launch done");
        // --seconds S (2026-12-01): back to back until S seconds of GPU events, as tcgemm.
        let seconds: f64 = opt("--seconds").and_then(|v| v.parse().ok()).unwrap_or(0.0);
        if launches > 0 || seconds > 0.0 {
            let mut ev: Vec<*mut c_void> = vec![std::ptr::null_mut()];
            ok(cudaEventCreate(&mut ev[0]), "cudaEventCreate");
            ok(cudaEventRecord(ev[0], std::ptr::null_mut()), "cudaEventRecord");
            let mut done = 0usize;
            loop {
                if seconds <= 0.0 && ev.len() > launches {
                    break;
                }
                let mut e = std::ptr::null_mut();
                ok(cudaEventCreate(&mut e), "cudaEventCreate");
                ok(cublasSgemm_v2(h, 0, 0, n, n, n, &one, db, n, da, n, &zero, dc, n), "a timed launch");
                ok(cudaEventRecord(e, std::ptr::null_mut()), "cudaEventRecord");
                ev.push(e);
                if seconds > 0.0 {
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
            }
            let launches = ev.len() - 1;
            ok(cudaEventSynchronize(ev[launches]), "cudaEventSynchronize");
            let mut ms: Vec<f32> = Vec::with_capacity(launches);
            for i in 0..launches {
                let mut t = 0f32;
                ok(cudaEventElapsedTime(&mut t, ev[i], ev[i + 1]), "cudaEventElapsedTime");
                ms.push(t);
            }
            let mut sorted = ms.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let ops = 2.0 * (side() as f64).powi(3);
            let total: f64 = ms.iter().map(|&t| t as f64).sum();
            let median = sorted[sorted.len() / 2] as f64;
            println!("cublashost: cuBLAS SGEMM: launch times (GPU events) median {median:.4} ms, lowest {:.4}, highest {:.4}, all {launches}; teraflops at the median {:.4}", sorted[0], sorted[launches - 1], ops / (median * 1e-3) / 1e12);
            println!("cublashost: cuBLAS SGEMM: all {launches} launches in {total:.1} ms (GPU events, summed), mean {:.4} ms; teraflops over all of them {:.4}", total / launches as f64, ops * launches as f64 / (total * 1e-3) / 1e12);
        }
    }
}
