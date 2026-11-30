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
    fn cudaEventElapsedTime(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> i32;
    fn cublasSgemm_v2(h: *mut c_void, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: *const f32, a: *const c_void, lda: i32, b: *const c_void, ldb: i32, beta: *const f32, c: *mut c_void, ldc: i32) -> i32;
}

const N: u64 = 8192;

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
    let ha: Vec<f32> = (0..N * N).map(|i| if ones { 1.0 } else { value(i, 0x1111) }).collect();
    let hb: Vec<f32> = (0..N * N).map(|i| if ones { 1.0 } else { value(i, 0x2222) }).collect();
    if ones {
        println!("cublashost: A and B are all 1.0 (--fill ones)");
    }
    let size = (N * N * 4) as usize;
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
        let n = N as i32;
        // Row-major C = A B is column-major C^T = B^T A^T: sgemm(N, N, n, m, k, B, A).
        let sgemm = |what: &str| {
            ok(cublasSgemm_v2(h, 0, 0, n, n, n, &one, db, n, da, n, &zero, dc, n), what);
            ok(cudaDeviceSynchronize(), what);
        };
        ok(cudaMemset(dc, 0xFF, size), "poison C");
        sgemm("the checking launch");
        let mut places: Vec<u64> = vec![0, 1, N - 1, N, N * N / 2 + 7, N * N - 1];
        let mut seed = 0x9E37_79B9u32;
        while places.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push((seed as u64 * 0x1_0001) % (N * N));
        }
        let (mut worst, mut bad) = (0f64, Vec::new());
        for &p in &places {
            let mut got = 0f32;
            ok(cudaMemcpy(&mut got as *mut f32 as *mut c_void, (dc as *const u8).add(4 * p as usize) as *const c_void, 4, 2), "C from the card");
            let (row, col) = (p / N, p % N);
            let (mut exact, mut scale) = (0f64, 0f64);
            for j in 0..N {
                let t = ha[(row * N + j) as usize] as f64 * hb[(j * N + col) as usize] as f64;
                exact += t;
                scale += t.abs();
            }
            let err = (got as f64 - exact).abs() / scale;
            worst = worst.max(err);
            if !got.is_finite() || err > 1e-4 {
                bad.push(format!("word {p}: {got}, exact {exact}"));
            }
        }
        if !bad.is_empty() {
            eprintln!("cublashost: cuBLAS SGEMM is WRONG ({} of 64): {}", bad.len(), bad[..bad.len().min(4)].join("; "));
            std::process::exit(1);
        }
        println!("cublashost: cuBLAS SGEMM: RIGHT, 64 of 64 words within 1e-4 of the exact sum (largest error {worst:.3e} of sum |a b|)");
        ok(cudaMemset(dc, 0xFF, size), "poison C");
        sgemm("the measured launch");
        println!("cublashost: the measured launch done");
        if launches > 0 {
            let mut ev: Vec<*mut c_void> = vec![std::ptr::null_mut(); launches + 1];
            for e in ev.iter_mut() {
                ok(cudaEventCreate(e), "cudaEventCreate");
            }
            ok(cudaEventRecord(ev[0], std::ptr::null_mut()), "cudaEventRecord");
            for i in 0..launches {
                ok(cublasSgemm_v2(h, 0, 0, n, n, n, &one, db, n, da, n, &zero, dc, n), "a timed launch");
                ok(cudaEventRecord(ev[i + 1], std::ptr::null_mut()), "cudaEventRecord");
            }
            ok(cudaEventSynchronize(ev[launches]), "cudaEventSynchronize");
            let mut ms: Vec<f32> = Vec::with_capacity(launches);
            for i in 0..launches {
                let mut t = 0f32;
                ok(cudaEventElapsedTime(&mut t, ev[i], ev[i + 1]), "cudaEventElapsedTime");
                ms.push(t);
            }
            let mut sorted = ms.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let ops = 2.0 * (N as f64).powi(3);
            let total: f64 = ms.iter().map(|&t| t as f64).sum();
            let median = sorted[sorted.len() / 2] as f64;
            println!("cublashost: cuBLAS SGEMM: launch times (GPU events) median {median:.4} ms, lowest {:.4}, highest {:.4}, all {launches}; teraflops at the median {:.4}", sorted[0], sorted[launches - 1], ops / (median * 1e-3) / 1e12);
            println!("cublashost: cuBLAS SGEMM: all {launches} launches in {total:.1} ms (GPU events, summed), mean {:.4} ms; teraflops over all of them {:.4}", total / launches as f64, ops * launches as f64 / (total * 1e-3) / 1e12);
        }
    }
}
