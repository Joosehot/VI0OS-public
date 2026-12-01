//! cuBLAS Tensor Core baselines at 8192 x 8192 x 8192, measured the way GOLDEN was (RESULTS.md).
//!
//! --mode fp16 : cublasGemmEx, A and B CUDA_R_16F, C CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
//! --mode bf16 : the same with A and B CUDA_R_16BF
//! --mode tf32 : cublasSgemm with cublasSetMathMode(CUBLAS_TF32_TENSOR_OP_MATH)
//! --mode int8 : cublasLtMatmul, A and B CUDA_R_8I, C CUDA_R_32I, CUBLAS_COMPUTE_32I, scale CUDA_R_32I,
//!               A transposed (TN, column-major), the layout the cuBLASLt docs give for int8 IMMA
//!
//! Enum values and signatures from the CUDA 12.4 headers (library_types.h, cublas_api.h, cublasLt.h).
//!
//! --fill golden (default): ncuhost's inputs (value(i, 0x1111) for A, value(i, 0x2222) for B,
//!   row-major, in -2 .. 2), turned into the mode's input type (fp16/bf16 round to nearest even;
//!   int8 q = round(63.5 v), the result divided by 63.5^2). Launch 1's whole C is compared with
//!   GOLDEN's FP32 output (--golden-c, SHA-256 654d34ed...2efa): the largest |difference|.
//! --fill ones: A and B all 1 (as GOLDEN's one-minute run); every word of launch 1 must be 8192.
//!
//! Launch 2 is the measured one, alone between cudaProfilerStart and cudaProfilerStop (ncu
//! --profile-from-start off profiles it). --launches N: N more back to back, each between two GPU
//! events; the median and the mean over all of them. cuBLAS is closed source: measured, never opened.
mod exact8;

use std::ffi::c_void;
use std::ptr::null_mut;

#[allow(non_snake_case)]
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
    fn cublasCreate_v2(h: *mut *mut c_void) -> i32;
    fn cublasSetMathMode(h: *mut c_void, mode: i32) -> i32;
    fn cublasSgemm_v2(h: *mut c_void, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: *const f32, a: *const c_void, lda: i32, b: *const c_void, ldb: i32, beta: *const f32, c: *mut c_void, ldc: i32) -> i32;
    fn cublasGemmEx(h: *mut c_void, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: *const c_void, a: *const c_void, at: i32, lda: i32, b: *const c_void, bt: i32, ldb: i32, beta: *const c_void, c: *mut c_void, ct: i32, ldc: i32, compute: i32, algo: i32) -> i32;
    fn cublasLtCreate(h: *mut *mut c_void) -> i32;
    fn cublasLtMatmulDescCreate(d: *mut *mut c_void, compute: i32, scale: i32) -> i32;
    fn cublasLtMatmulDescSetAttribute(d: *mut c_void, attr: i32, buf: *const c_void, size: usize) -> i32;
    fn cublasLtMatrixLayoutCreate(l: *mut *mut c_void, ty: i32, rows: u64, cols: u64, ld: i64) -> i32;
    fn cublasLtMatmulPreferenceCreate(p: *mut *mut c_void) -> i32;
    fn cublasLtMatmulPreferenceSetAttribute(p: *mut c_void, attr: i32, buf: *const c_void, size: usize) -> i32;
    fn cublasLtMatmulAlgoGetHeuristic(h: *mut c_void, d: *mut c_void, a: *mut c_void, b: *mut c_void, c: *mut c_void, dd: *mut c_void, p: *mut c_void, n: i32, out: *mut Heuristic, count: *mut i32) -> i32;
    fn cublasLtMatmul(h: *mut c_void, d: *mut c_void, alpha: *const c_void, a: *const c_void, ad: *mut c_void, b: *const c_void, bd: *mut c_void, beta: *const c_void, c: *const c_void, cd: *mut c_void, dd: *mut c_void, ddesc: *mut c_void, algo: *const [u64; 8], ws: *mut c_void, wss: usize, stream: *mut c_void) -> i32;
}

// cublasLtMatmulHeuristicResult_t (cublasLt.h): algo (8 x u64), workspaceSize, state, wavesCount, reserved[4].
#[repr(C)]
#[derive(Clone, Copy)]
struct Heuristic {
    algo: [u64; 8],
    workspace: usize,
    state: i32,
    waves: f32,
    reserved: [i32; 4],
}

/// The side: --n N (default 8192; 2026-12-01 for the release's 4096 and 16384 runs).
/// exact8 stays at 8192 (its golden output is 8192^3).
pub const N: u64 = 8192;
pub fn side() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let a: Vec<String> = std::env::args().collect();
        a.iter().position(|x| x == "--n").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8192)
    })
}
const R_32F: i32 = 0;
const R_16F: i32 = 2;
const R_8I: i32 = 3;
const R_32I: i32 = 10;
const R_16BF: i32 = 14;
const COMPUTE_32F: i32 = 68;
const COMPUTE_32I: i32 = 72;
const GEMM_DEFAULT: i32 = -1;
const TF32_TENSOR_OP_MATH: i32 = 3;
const OP_N: i32 = 0;
const OP_T: i32 = 1;
const LT_TRANSA: i32 = 3;
const LT_TRANSB: i32 = 4;
const LT_PREF_MAX_WORKSPACE: i32 = 1;
const INT8_SCALE: f32 = 63.5;

fn value(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

// IEEE 754 binary32 -> binary16, round to nearest even (finite inputs; overflow to infinity).
fn to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let man = x & 0x7f_ffff;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let (mut h, rem, mid) = (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1));
        if rem > mid || (rem == mid && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

fn from_f16(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    if e == 0 { s * m * 2f32.powi(-24) } else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

// binary32 -> bfloat16, round to nearest even (no NaN in the inputs).
fn to_bf16(v: f32) -> u16 {
    let x = v.to_bits();
    ((x + 0x7fff + ((x >> 16) & 1)) >> 16) as u16
}

fn ok(r: i32, what: &str) {
    if r != 0 {
        eprintln!("tensorhost: {what} failed ({r})");
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let mode = opt("--mode").unwrap_or_default();
    if !["fp16", "bf16", "tf32", "int8", "exact8"].contains(&mode.as_str()) {
        eprintln!("tensorhost: --mode fp16|bf16|tf32|int8|exact8");
        std::process::exit(2);
    }
    let ones = opt("--fill").as_deref() == Some("ones");
    // --fill res256 (int8 only): the golden inputs' remainders mod 256 (x 2^23 mod 256 as an int8),
    // the same data as tools/tcprobe tcgemm; checked against the CPU's int32 sums.
    let res256 = opt("--fill").as_deref() == Some("res256");
    // --fill int2 (int8 only, 2026-12-01): INT2 values -2 .. 1 (floor(v + 2) - 2 of the golden
    // inputs, as tools/tcprobe tcgemm --int2), checked against the CPU's int32 sums.
    let int2 = opt("--fill").as_deref() == Some("int2");
    let mut launches: usize = opt("--launches").and_then(|v| v.parse().ok()).unwrap_or(0);
    // --seconds S: launch back to back until the GPU events say S seconds of launches are done
    // (checked without waiting, on the newest event the GPU has reached), instead of a fixed --launches.
    let seconds: f64 = opt("--seconds").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let golden_path = opt("--golden-c");
    if !ones && !res256 && !int2 && golden_path.is_none() {
        eprintln!("tensorhost: --fill golden needs --golden-c FILE (GOLDEN's 8192^3 FP32 output)");
        std::process::exit(2);
    }
    if mode == "exact8" {
        let lt = unsafe { lt_int8() };
        exact8::run(&lt, ones, golden_path, seconds, launches);
        return;
    }
    let (n, nn) = (side() as i32, (side() * side()) as usize);
    let ha: Vec<f32> = (0..side() * side()).map(|i| if ones { 1.0 } else { value(i, 0x1111) }).collect();
    let hb: Vec<f32> = (0..side() * side()).map(|i| if ones { 1.0 } else { value(i, 0x2222) }).collect();
    println!("tensorhost: mode {mode}, A and B {}", if ones { "all 1 (--fill ones)" } else if res256 { "the golden inputs' remainders mod 256 (--fill res256)" } else if int2 { "INT2 values -2 .. 1 (--fill int2)" } else { "the golden inputs" });

    // The inputs in the mode's type, and what the card multiplies (as f32/f64) for the exact sums.
    let (abytes, a_dev, b_dev): (usize, Vec<u8>, Vec<u8>) = match mode.as_str() {
        "fp16" | "bf16" => {
            let conv = if mode == "fp16" { to_f16 } else { to_bf16 };
            if mode == "fp16" {
                // Self-check of the conversion: each result is the nearest binary16 (no neighbour closer).
                for &v in ha.iter().take(1 << 20).chain(hb.iter().take(1 << 20)) {
                    let h = to_f16(v);
                    let d = (from_f16(h) as f64 - v as f64).abs();
                    for nb in [h.wrapping_add(1), h.wrapping_sub(1)] {
                        if nb & 0x7fff != 0x7fff && (nb ^ h) & 0x8000 == 0 && (from_f16(nb) as f64 - v as f64).abs() < d {
                            eprintln!("tensorhost: f16 conversion of {v} is not the nearest");
                            std::process::exit(1);
                        }
                    }
                }
            }
            let to = |v: &Vec<f32>| v.iter().flat_map(|&x| conv(x).to_le_bytes()).collect::<Vec<u8>>();
            (2, to(&ha), to(&hb))
        }
        "tf32" => (4, ha.iter().flat_map(|x| x.to_le_bytes()).collect(), hb.iter().flat_map(|x| x.to_le_bytes()).collect()),
        _ => {
            let q = |x: f32| (x * INT8_SCALE).round().clamp(-127.0, 127.0) as i8;
            let r256 = |x: f32| ((x as f64 * 8388608.0) as i64).rem_euclid(256) as u8 as i8;
            let small = |x: f32| ((x as f64 + 2.0).floor().clamp(0.0, 3.0)) as i8 - 2;
            let q = |x: f32| if ones { 1i8 } else if res256 { r256(x) } else if int2 { small(x) } else { q(x) };
            // TN, column-major: Lt's A is K x M (ld K) = row-major A as it is; Lt's B is K x N (ld K),
            // so B is written transposed: buf[k + j K] = B[k][j]. D is M x N column-major: D[i + j M] = C[i][j].
            let a: Vec<u8> = ha.iter().map(|&x| q(x) as u8).collect();
            let mut b = vec![0u8; nn];
            for k in 0..side() as usize {
                for j in 0..side() as usize {
                    b[k + j * side() as usize] = q(hb[k * side() as usize + j]) as u8;
                }
            }
            (1, a, b)
        }
    };
    let csize = nn * 4;
    let (mut da, mut db, mut dc) = (null_mut(), null_mut(), null_mut());
    unsafe {
        ok(cudaMalloc(&mut da, nn * abytes), "cudaMalloc A");
        ok(cudaMalloc(&mut db, nn * abytes), "cudaMalloc B");
        ok(cudaMalloc(&mut dc, csize), "cudaMalloc C");
        ok(cudaMemcpy(da, a_dev.as_ptr() as *const c_void, nn * abytes, 1), "copy A");
        ok(cudaMemcpy(db, b_dev.as_ptr() as *const c_void, nn * abytes, 1), "copy B");
        drop(a_dev);
        drop(b_dev);

        let mut h = null_mut();
        ok(cublasCreate_v2(&mut h), "cublasCreate");
        let (one, zero) = (1.0f32, 0.0f32);
        let (ione, izero) = (1i32, 0i32);
        // cuBLASLt state for int8.
        let (mut lt, mut desc, mut al, mut bl, mut cl, mut pref) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
        let mut heur = Heuristic { algo: [0; 8], workspace: 0, state: 0, waves: 0.0, reserved: [0; 4] };
        let mut ws: *mut c_void = null_mut();
        let ws_size: u64 = 32 << 20;
        match mode.as_str() {
            "tf32" => ok(cublasSetMathMode(h, TF32_TENSOR_OP_MATH), "cublasSetMathMode TF32_TENSOR_OP"),
            "int8" => {
                ok(cublasLtCreate(&mut lt), "cublasLtCreate");
                ok(cublasLtMatmulDescCreate(&mut desc, COMPUTE_32I, R_32I), "cublasLtMatmulDescCreate");
                ok(cublasLtMatmulDescSetAttribute(desc, LT_TRANSA, &OP_T as *const i32 as *const c_void, 4), "TRANSA");
                ok(cublasLtMatmulDescSetAttribute(desc, LT_TRANSB, &OP_N as *const i32 as *const c_void, 4), "TRANSB");
                ok(cublasLtMatrixLayoutCreate(&mut al, R_8I, side(), side(), side() as i64), "layout A");
                ok(cublasLtMatrixLayoutCreate(&mut bl, R_8I, side(), side(), side() as i64), "layout B");
                ok(cublasLtMatrixLayoutCreate(&mut cl, R_32I, side(), side(), side() as i64), "layout C");
                ok(cublasLtMatmulPreferenceCreate(&mut pref), "preference");
                ok(cublasLtMatmulPreferenceSetAttribute(pref, LT_PREF_MAX_WORKSPACE, &ws_size as *const u64 as *const c_void, 8), "workspace preference");
                ok(cudaMalloc(&mut ws, ws_size as usize), "cudaMalloc workspace");
                let mut count = 0;
                ok(cublasLtMatmulAlgoGetHeuristic(lt, desc, al, bl, cl, cl, pref, 1, &mut heur, &mut count), "heuristic");
                if count < 1 || heur.state != 0 {
                    eprintln!("tensorhost: cuBLASLt has no int8 algorithm for this layout (count {count}, state {})", heur.state);
                    std::process::exit(1);
                }
                println!("tensorhost: cuBLASLt int8 heuristic: workspace {} bytes, waves {:.3}", heur.workspace, heur.waves);
            }
            _ => {}
        }
        let at = if mode == "fp16" { R_16F } else { R_16BF };
        // Row-major C = A B is column-major C^T = B^T A^T: gemm(N, N, n, m, k, B, A) (as cublashost).
        let gemm = |what: &str| {
            let r = match mode.as_str() {
                "tf32" => cublasSgemm_v2(h, OP_N, OP_N, n, n, n, &one, db, n, da, n, &zero, dc, n),
                "int8" => cublasLtMatmul(lt, desc, &ione as *const i32 as *const c_void, da, al, db, bl, &izero as *const i32 as *const c_void, dc, cl, dc, cl, &heur.algo, ws, heur.workspace, null_mut()),
                _ => cublasGemmEx(h, OP_N, OP_N, n, n, n, &one as *const f32 as *const c_void, db, at, n, da, at, n, &zero as *const f32 as *const c_void, dc, R_32F, n, COMPUTE_32F, GEMM_DEFAULT),
            };
            ok(r, what);
        };

        ok(cudaMemset(dc, 0xFF, csize), "poison C");
        gemm("the checking launch");
        ok(cudaDeviceSynchronize(), "the checking launch");
        let mut hc = vec![0u32; nn];
        ok(cudaMemcpy(hc.as_mut_ptr() as *mut c_void, dc, csize, 2), "C from the card");
        // C[i][j] as f64, in GOLDEN's row-major order.
        let got = |p: usize| -> f64 {
            if mode == "int8" {
                let (i, j) = (p / side() as usize, p % side() as usize);
                let v = hc[i + j * side() as usize] as i32 as f64;
                if ones { v } else { v / (INT8_SCALE as f64 * INT8_SCALE as f64) }
            } else {
                f32::from_bits(hc[p]) as f64
            }
        };
        if res256 || int2 {
            let r = |x: f32| if int2 { ((x as f64 + 2.0).floor().clamp(0.0, 3.0)) as i64 - 2 } else { ((x as f64 * 8388608.0) as i64).rem_euclid(256) as u8 as i8 as i64 };
            let mut bad = 0;
            let mut seed = 0x9E37_79B9u32;
            for n in 0..4096u64 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let p = if n < 2 { n } else { (seed as u64 * 0x1_0001) % (side() * side()) } as usize;
                let (i, j) = (p / side() as usize, p % side() as usize);
                let want: i64 = (0..side() as usize).map(|k| r(ha[i * side() as usize + k]) * r(hb[k * side() as usize + j])).sum();
                if hc[i + j * side() as usize] as i32 as i64 != want {
                    bad += 1;
                }
            }
            if bad != 0 {
                eprintln!("tensorhost: int8 is WRONG on the {} data: {bad} of 4096 words", if int2 { "INT2" } else { "remainder" });
                std::process::exit(1);
            }
            println!("tensorhost: int8 ({0} x {0} x {0}): RIGHT, 4096 of 4096 checked words equal the CPU's int32 sums of {1}", side(), if int2 { "the INT2 values (-2 .. 1)" } else { "the remainders mod 256" });
            // --save-c FILE: the whole C as int32, row-major (C[i][j] = D[i + j M]), little-endian.
            if let Some(path) = opt("--save-c") {
                let n = side() as usize;
                let mut bytes = Vec::with_capacity(4 * nn);
                for i in 0..n {
                    for j in 0..n {
                        bytes.extend_from_slice(&(hc[i + j * n] as i32).to_le_bytes());
                    }
                }
                std::fs::write(&path, &bytes).expect("write --save-c");
                println!("tensorhost: C saved to {path} ({} bytes, row-major)", bytes.len());
            }
        } else if ones {
            let bad = (0..nn).filter(|&p| got(p) != 8192.0).count();
            if bad != 0 {
                eprintln!("tensorhost: {mode} is WRONG on all-1 inputs: {bad} words are not 8192");
                std::process::exit(1);
            }
            println!("tensorhost: {mode}: RIGHT, all {nn} words are 8192");
        } else {
            let bytes = std::fs::read(golden_path.as_ref().unwrap()).expect("read --golden-c");
            assert_eq!(bytes.len(), csize, "--golden-c is not 8192^2 f32");
            let gold = |p: usize| f32::from_le_bytes(bytes[4 * p..4 * p + 4].try_into().unwrap()) as f64;
            let (mut worst, mut at_p, mut gmax, mut nonfinite) = (0f64, 0usize, 0f64, 0usize);
            for p in 0..nn {
                let (g, c) = (gold(p), got(p));
                if !c.is_finite() {
                    nonfinite += 1;
                    continue;
                }
                gmax = gmax.max(g.abs());
                let e = (c - g).abs();
                if e > worst {
                    worst = e;
                    at_p = p;
                }
            }
            let (row, col) = (at_p / side() as usize, at_p % side() as usize);
            let scale: f64 = (0..side() as usize).map(|j| (ha[row * side() as usize + j] as f64 * hb[j * side() as usize + col] as f64).abs()).sum();
            println!("tensorhost: {mode} vs GOLDEN's FP32 output, all {nn} words: largest |difference| {worst:.6e} at word {at_p} (row {row}, col {col}: {mode} {:.6}, GOLDEN {:.6}); that word's sum |a b| {scale:.3}, so {:.3e} of it; largest |GOLDEN| {gmax:.3}; non-finite words {nonfinite}", got(at_p), gold(at_p), worst / scale);
        }
        drop(hc);

        ok(cudaMemset(dc, 0xFF, csize), "poison C");
        ok(cudaDeviceSynchronize(), "poison C");
        ok(cudaProfilerStart(), "cudaProfilerStart");
        gemm("the measured launch");
        ok(cudaDeviceSynchronize(), "the measured launch");
        ok(cudaProfilerStop(), "cudaProfilerStop");
        println!("tensorhost: the measured launch done");
        if seconds > 0.0 {
            let mut ev: Vec<*mut c_void> = vec![null_mut()];
            ok(cudaEventCreate(&mut ev[0]), "cudaEventCreate");
            ok(cudaEventRecord(ev[0], null_mut()), "cudaEventRecord");
            // done = the newest event the GPU has reached (the host runs far ahead of the GPU,
            // so a fixed distance back is never reached).
            let mut done = 0usize;
            loop {
                let mut e = null_mut();
                ok(cudaEventCreate(&mut e), "cudaEventCreate");
                gemm("a timed launch");
                ok(cudaEventRecord(e, null_mut()), "cudaEventRecord");
                ev.push(e);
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
            launches = ev.len() - 1;
            report(&ev, launches, &mode);
        } else if launches > 0 {
            let mut ev: Vec<*mut c_void> = vec![null_mut(); launches + 1];
            for e in ev.iter_mut() {
                ok(cudaEventCreate(e), "cudaEventCreate");
            }
            ok(cudaEventRecord(ev[0], null_mut()), "cudaEventRecord");
            for i in 0..launches {
                gemm("a timed launch");
                ok(cudaEventRecord(ev[i + 1], null_mut()), "cudaEventRecord");
            }
            report(&ev, launches, &mode);
        }
    }
}

fn report(ev: &[*mut c_void], launches: usize, mode: &str) {
    unsafe {
        {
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
            let unit = if mode == "int8" { "tera-ops" } else { "teraflops" };
            println!("tensorhost: {mode}: launch times (GPU events) median {median:.4} ms, lowest {:.4}, highest {:.4}, all {launches}; {unit} at the median {:.4}", sorted[0], sorted[launches - 1], ops / (median * 1e-3) / 1e12);
            println!("tensorhost: {mode}: all {launches} launches in {total:.1} ms (GPU events, summed), mean {:.4} ms; {unit} over all of them {:.4}", total / launches as f64, ops * launches as f64 / (total * 1e-3) / 1e12);
        }
    }
}

/// cuBLASLt's INT8 state as --mode int8 makes it (TN, column-major, its first heuristic choice).
pub(crate) struct LtState {
    pub lt: *mut c_void,
    pub desc: *mut c_void,
    pub al: *mut c_void,
    pub bl: *mut c_void,
    pub cl: *mut c_void,
    pub heur: Heuristic,
    pub ws: *mut c_void,
}

unsafe fn lt_int8() -> LtState {
    let (mut lt, mut desc, mut al, mut bl, mut cl, mut pref) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
    let mut heur = Heuristic { algo: [0; 8], workspace: 0, state: 0, waves: 0.0, reserved: [0; 4] };
    let mut ws: *mut c_void = null_mut();
    let ws_size: u64 = 32 << 20;
    ok(cublasLtCreate(&mut lt), "cublasLtCreate");
    ok(cublasLtMatmulDescCreate(&mut desc, COMPUTE_32I, R_32I), "cublasLtMatmulDescCreate");
    ok(cublasLtMatmulDescSetAttribute(desc, LT_TRANSA, &OP_T as *const i32 as *const c_void, 4), "TRANSA");
    ok(cublasLtMatmulDescSetAttribute(desc, LT_TRANSB, &OP_N as *const i32 as *const c_void, 4), "TRANSB");
    ok(cublasLtMatrixLayoutCreate(&mut al, R_8I, side(), side(), side() as i64), "layout A");
    ok(cublasLtMatrixLayoutCreate(&mut bl, R_8I, side(), side(), side() as i64), "layout B");
    ok(cublasLtMatrixLayoutCreate(&mut cl, R_32I, side(), side(), side() as i64), "layout C");
    ok(cublasLtMatmulPreferenceCreate(&mut pref), "preference");
    ok(cublasLtMatmulPreferenceSetAttribute(pref, LT_PREF_MAX_WORKSPACE, &ws_size as *const u64 as *const c_void, 8), "workspace preference");
    ok(cudaMalloc(&mut ws, ws_size as usize), "cudaMalloc workspace");
    let mut count = 0;
    ok(cublasLtMatmulAlgoGetHeuristic(lt, desc, al, bl, cl, cl, pref, 1, &mut heur, &mut count), "heuristic");
    if count < 1 || heur.state != 0 {
        eprintln!("tensorhost: cuBLASLt has no int8 algorithm for this layout (count {count}, state {})", heur.state);
        std::process::exit(1);
    }
    println!("tensorhost: cuBLASLt int8 heuristic: workspace {} bytes, waves {:.3}", heur.workspace, heur.waves);
    LtState { lt, desc, al, bl, cl, heur, ws }
}
