//! --mode exact8: the exact FP32 product by 8 INT8 Tensor Core products (Nuome's construction,
//! src/golden_tensor.rs S5 in Nuome; Ozaki scheme II's idea: Ozaki, Uchino, Imamura, arXiv
//! 2504.08009). The whole way runs on the card, from the FP32 A and B to the FP32 C:
//!
//! 1. `residues` (our kernel): each input times 2^23 is an integer |x| <= 2^24 (the golden inputs'
//!    frame, checked by Nuome on all of them; the kernel checks it again and counts the words that
//!    are not); its remainders mod 256, 255, 253, 251, 247, 241, 239, 233 in the int8 range.
//! 2. 8 cuBLASLt INT8 products (int32 sums, exact: |sum| <= 8192 * 128 * 128 = 2^27).
//! 3. `rebuild` (our kernel): Garner's mixed radix gives the sum X in [0, P), P = 2^63.58 < 2^64
//!    (u64); the true sum is X or X - P (|sum| <= 2^61). One rounding: __ll2float_rn (CUDA math
//!    API: int64 to float, round to nearest even), then times 2^-46 (exact).
//!
//! Our kernels are compiled at run time by NVRTC (no host compiler is installed).
use crate::{ok, value, LtState, N};
use std::ffi::{c_void, CString};
use std::ptr::null_mut;

#[allow(non_snake_case)]
extern "C" {
    fn nvrtcCreateProgram(p: *mut *mut c_void, src: *const i8, name: *const i8, n: i32, h: *const *const i8, hn: *const *const i8) -> i32;
    fn nvrtcCompileProgram(p: *mut c_void, n: i32, opts: *const *const i8) -> i32;
    fn nvrtcGetPTXSize(p: *mut c_void, s: *mut usize) -> i32;
    fn nvrtcGetPTX(p: *mut c_void, ptx: *mut i8) -> i32;
    fn nvrtcGetProgramLogSize(p: *mut c_void, s: *mut usize) -> i32;
    fn nvrtcGetProgramLog(p: *mut c_void, log: *mut i8) -> i32;
    fn cuModuleLoadData(m: *mut *mut c_void, image: *const c_void) -> i32;
    fn cuModuleGetFunction(f: *mut *mut c_void, m: *mut c_void, name: *const i8) -> i32;
    fn cuLaunchKernel(f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void) -> i32;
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
    fn cublasLtMatmul(h: *mut c_void, d: *mut c_void, alpha: *const c_void, a: *const c_void, ad: *mut c_void, b: *const c_void, bd: *mut c_void, beta: *const c_void, c: *const c_void, cd: *mut c_void, dd: *mut c_void, ddesc: *mut c_void, algo: *const [u64; 8], ws: *mut c_void, wss: usize, stream: *mut c_void) -> i32;
}

pub const MODULI: [i64; 8] = [256, 255, 253, 251, 247, 241, 239, 233];

const SRC: &str = r#"
__constant__ int P[8] = {256, 255, 253, 251, 247, 241, 239, 233};
__constant__ unsigned long long M[8];   // M[t] = P[0] .. P[t-1]
__constant__ int INV[8];                // M[t]^-1 mod P[t]

// x: n = side^2 FP32 words, row-major. out: 8 planes of n int8. transpose: B is written
// column-major (its word (k, j) at k + j side), as cuBLASLt's TN layout wants.
extern "C" __global__ void residues(const float* x, signed char* out, long long n, int side, int transpose, unsigned int* outside) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = x[i] * 8388608.0f;                 // times 2^23: exact (a power of two)
    long long v = __float2ll_rn(s);
    if ((float)v != s || v > 16777216LL || v < -16777216LL) atomicAdd(outside, 1u);
    long long o = i;
    if (transpose) { long long r = i / side, c = i % side; o = r + c * (long long)side; }
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        int p = P[t];
        int r = (int)(v % p);
        if (r < 0) r += p;
        if (r >= (p + 1) / 2) r -= p;
        out[t * n + o] = (signed char)r;
    }
}

// c: 8 planes of int32 sums, column-major (word (i, j) at i + j side). out: row-major FP32.
extern "C" __global__ void rebuild(const int* c, float* out, long long n, int side) {
    long long w = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (w >= n) return;
    long long i = w / side, j = w % side;
    long long s = i + j * (long long)side;
    unsigned long long X = 0;
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        int p = P[t];
        int r = c[t * n + s] % p;
        if (r < 0) r += p;
        int xm = (int)(X % (unsigned long long)p);
        int d = r - xm;
        if (d < 0) d += p;
        int tt = (int)(((long long)d * INV[t]) % p);
        X += (unsigned long long)tt * M[t];
    }
    unsigned long long PP = M[7] * 233ULL;
    long long x = (X > PP / 2) ? -(long long)(PP - X) : (long long)X;
    out[w] = __ll2float_rn(x) * 1.4210854715202004e-14f;   // 2^-46, exact
}
"#;

fn modinv(a: i64, p: i64) -> i64 {
    (1..p).find(|&x| (a % p) * x % p == 1).expect("inverse")
}

struct Kernels {
    residues: *mut c_void,
    rebuild: *mut c_void,
}

unsafe fn compile() -> (Kernels, *mut c_void) {
    let src = CString::new(SRC).unwrap();
    let name = CString::new("exact8.cu").unwrap();
    let mut prog = null_mut();
    ok(nvrtcCreateProgram(&mut prog, src.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()), "nvrtcCreateProgram");
    let opts: Vec<CString> = ["--gpu-architecture=compute_89", "--std=c++14"].iter().map(|s| CString::new(*s).unwrap()).collect();
    let optp: Vec<*const i8> = opts.iter().map(|s| s.as_ptr()).collect();
    let r = nvrtcCompileProgram(prog, optp.len() as i32, optp.as_ptr());
    if r != 0 {
        let mut n = 0;
        nvrtcGetProgramLogSize(prog, &mut n);
        let mut log = vec![0i8; n];
        nvrtcGetProgramLog(prog, log.as_mut_ptr());
        eprintln!("tensorhost: NVRTC failed: {}", String::from_utf8_lossy(&log.iter().map(|&c| c as u8).collect::<Vec<_>>()));
        std::process::exit(1);
    }
    let mut n = 0;
    ok(nvrtcGetPTXSize(prog, &mut n), "nvrtcGetPTXSize");
    let mut ptx = vec![0i8; n];
    ok(nvrtcGetPTX(prog, ptx.as_mut_ptr()), "nvrtcGetPTX");
    let mut m = null_mut();
    ok(cuModuleLoadData(&mut m, ptx.as_ptr() as *const c_void), "cuModuleLoadData");
    let (mut f1, mut f2) = (null_mut(), null_mut());
    ok(cuModuleGetFunction(&mut f1, m, CString::new("residues").unwrap().as_ptr()), "residues");
    ok(cuModuleGetFunction(&mut f2, m, CString::new("rebuild").unwrap().as_ptr()), "rebuild");
    (Kernels { residues: f1, rebuild: f2 }, m)
}

extern "C" {
    fn cuModuleGetGlobal_v2(dptr: *mut u64, bytes: *mut usize, m: *mut c_void, name: *const i8) -> i32;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, bytes: usize) -> i32;
}

unsafe fn set_constants(m: *mut c_void) {
    let mut mm = [0u64; 8];
    let mut inv = [0i32; 8];
    let mut prod: u128 = 1;
    for t in 0..8 {
        mm[t] = prod as u64;
        inv[t] = modinv((prod % MODULI[t] as u128) as i64, MODULI[t]) as i32;
        prod *= MODULI[t] as u128;
    }
    assert!(prod < (1u128 << 64));
    for (name, ptr, size) in [("M", mm.as_ptr() as *const c_void, 64usize), ("INV", inv.as_ptr() as *const c_void, 32)] {
        let (mut d, mut s) = (0u64, 0usize);
        ok(cuModuleGetGlobal_v2(&mut d, &mut s, m, CString::new(name).unwrap().as_ptr()), "cuModuleGetGlobal");
        assert_eq!(s, size);
        ok(cuMemcpyHtoD_v2(d, ptr, size), "constants");
    }
}

unsafe fn launch(f: *mut c_void, n: u64, params: &mut [*mut c_void], what: &str) {
    let blocks = ((n + 255) / 256) as u32;
    ok(cuLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, null_mut(), params.as_mut_ptr(), null_mut()), what);
}

/// RN (to nearest even) of x 2^-46 as FP32 (the CPU's check; |x| < 2^62, results normal).
fn round_exact(x: i128) -> f32 {
    if x == 0 {
        return 0.0;
    }
    let mag = x.unsigned_abs();
    let bits = 128 - mag.leading_zeros() as i32;
    let (mut q, mut sh) = (mag, 0);
    if bits > 24 {
        sh = bits - 24;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        q = mag >> sh;
        if rem > half || (rem == half && q & 1 == 1) {
            q += 1;
        }
    }
    let v = q as f64 * 2f64.powi(sh - 46);
    (if x < 0 { -v } else { v }) as f32
}

pub fn run(lt: &LtState, ones: bool, golden_path: Option<String>, seconds: f64, launches: usize) {
    let nn = (N * N) as usize;
    let ha: Vec<f32> = (0..N * N).map(|i| if ones { 1.0 } else { value(i, 0x1111) }).collect();
    let hb: Vec<f32> = (0..N * N).map(|i| if ones { 1.0 } else { value(i, 0x2222) }).collect();
    println!("tensorhost: mode exact8 (8 INT8 products by remainders mod {MODULI:?}), A and B {}", if ones { "all 1 (--fill ones)" } else { "the golden inputs" });
    unsafe {
        let (kern, module) = compile();
        set_constants(module);
        let (mut da, mut db, mut ra, mut rb, mut dc, mut out, mut outside) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
        ok(cudaMalloc(&mut da, nn * 4), "cudaMalloc A");
        ok(cudaMalloc(&mut db, nn * 4), "cudaMalloc B");
        ok(cudaMalloc(&mut ra, nn * 8), "cudaMalloc A remainders");
        ok(cudaMalloc(&mut rb, nn * 8), "cudaMalloc B remainders");
        ok(cudaMalloc(&mut dc, nn * 4 * 8), "cudaMalloc the 8 sums");
        ok(cudaMalloc(&mut out, nn * 4), "cudaMalloc C");
        ok(cudaMalloc(&mut outside, 4), "cudaMalloc counter");
        ok(cudaMemcpy(da, ha.as_ptr() as *const c_void, nn * 4, 1), "copy A");
        ok(cudaMemcpy(db, hb.as_ptr() as *const c_void, nn * 4, 1), "copy B");
        ok(cudaMemset(outside, 0, 4), "counter");
        let (one, zero) = (1i32, 0i32);
        let mut n64 = nn as i64;
        let mut side = N as i32;
        let (mut t0, mut t1) = (0i32, 1i32);
        let mut da_p = da;
        let mut db_p = db;
        let mut ra_p = ra;
        let mut rb_p = rb;
        let mut dc_p = dc;
        let mut out_p = out;
        let mut outside_p = outside;
        // One whole product, from FP32 A, B to FP32 C; marks: events after the remainders and the 8 products.
        let mut whole = |marks: Option<(*mut c_void, *mut c_void)>| {
            let mut pa: [*mut c_void; 6] = [&mut da_p as *mut _ as *mut c_void, &mut ra_p as *mut _ as *mut c_void, &mut n64 as *mut _ as *mut c_void, &mut side as *mut _ as *mut c_void, &mut t0 as *mut _ as *mut c_void, &mut outside_p as *mut _ as *mut c_void];
            launch(kern.residues, nn as u64, &mut pa, "residues A");
            let mut pb: [*mut c_void; 6] = [&mut db_p as *mut _ as *mut c_void, &mut rb_p as *mut _ as *mut c_void, &mut n64 as *mut _ as *mut c_void, &mut side as *mut _ as *mut c_void, &mut t1 as *mut _ as *mut c_void, &mut outside_p as *mut _ as *mut c_void];
            launch(kern.residues, nn as u64, &mut pb, "residues B");
            if let Some((e1, _)) = marks {
                ok(cudaEventRecord(e1, null_mut()), "event");
            }
            for t in 0..8 {
                let a_t = (ra_p as *mut u8).add(t * nn) as *const c_void;
                let b_t = (rb_p as *mut u8).add(t * nn) as *const c_void;
                let c_t = (dc_p as *mut u8).add(t * nn * 4) as *mut c_void;
                ok(cublasLtMatmul(lt.lt, lt.desc, &one as *const i32 as *const c_void, a_t, lt.al, b_t, lt.bl, &zero as *const i32 as *const c_void, c_t, lt.cl, c_t, lt.cl, &lt.heur.algo, lt.ws, lt.heur.workspace, null_mut()), "an INT8 product");
            }
            if let Some((_, e2)) = marks {
                ok(cudaEventRecord(e2, null_mut()), "event");
            }
            let mut pr: [*mut c_void; 4] = [&mut dc_p as *mut _ as *mut c_void, &mut out_p as *mut _ as *mut c_void, &mut n64 as *mut _ as *mut c_void, &mut side as *mut _ as *mut c_void];
            launch(kern.rebuild, nn as u64, &mut pr, "rebuild");
        };

        // Check 1: the whole product, then the CPU's exact sums for 4096 words.
        ok(cudaMemset(out, 0xFF, nn * 4), "poison C");
        whole(None);
        ok(cudaDeviceSynchronize(), "the checking product");
        let mut cnt = 0u32;
        ok(cudaMemcpy(&mut cnt as *mut u32 as *mut c_void, outside, 4, 2), "counter");
        if cnt != 0 {
            eprintln!("tensorhost: exact8: {cnt} input words are not integers in [-2^24, 2^24] times 2^-23; the method does not hold for them");
            std::process::exit(1);
        }
        let mut c1 = vec![0u32; nn];
        ok(cudaMemcpy(c1.as_mut_ptr() as *mut c_void, out, nn * 4, 2), "C from the card");
        let mut places: Vec<u64> = vec![0, 1, N - 1, N, N * N / 2 + 7, N * N - 1];
        let mut seed = 0x9E37_79B9u32;
        while places.len() < 4096 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push((seed as u64 * 0x1_0001) % (N * N));
        }
        let mut bad = 0;
        for &p in &places {
            let (row, col) = (p / N, p % N);
            let ex: i128 = (0..N).map(|k| (ha[(row * N + k) as usize] as f64 * 8388608.0) as i128 * (hb[(k * N + col) as usize] as f64 * 8388608.0) as i128).sum();
            if round_exact(ex).to_bits() != c1[p as usize] {
                bad += 1;
            }
        }
        if bad != 0 {
            eprintln!("tensorhost: exact8 is WRONG: {bad} of {} checked words are not the exact sum rounded once", places.len());
            std::process::exit(1);
        }
        println!("tensorhost: exact8: RIGHT, {} of {} checked words are the exact sum rounded once (the CPU's i128 sums), bit for bit", places.len(), places.len());
        // Check 2: a second whole product gives the same C, all words.
        ok(cudaMemset(out, 0xFF, nn * 4), "poison C");
        whole(None);
        ok(cudaDeviceSynchronize(), "the second product");
        let mut c2 = vec![0u32; nn];
        ok(cudaMemcpy(c2.as_mut_ptr() as *mut c_void, out, nn * 4, 2), "C from the card");
        let differ = c1.iter().zip(&c2).filter(|(a, b)| a != b).count();
        println!("tensorhost: exact8: a second product differs in {differ} of {nn} words");
        drop(c2);
        // Against GOLDEN's output (another order: not expected to be equal).
        if let Some(gp) = &golden_path {
            let bytes = std::fs::read(gp).expect("read --golden-c");
            let (mut same, mut worst) = (0usize, 0f64);
            for w in 0..nn {
                let g = u32::from_le_bytes(bytes[4 * w..4 * w + 4].try_into().unwrap());
                same += (g == c1[w]) as usize;
                worst = worst.max((f32::from_bits(g) as f64 - f32::from_bits(c1[w]) as f64).abs());
            }
            println!("tensorhost: exact8 vs GOLDEN's output (its own fma order), all {nn} words: {same} equal, largest |difference| {worst:.6e}");
        }
        drop(c1);

        // One product split in its stages (GPU events).
        let mut e: [*mut c_void; 4] = [null_mut(); 4];
        for x in e.iter_mut() {
            ok(cudaEventCreate(x), "cudaEventCreate");
        }
        ok(cudaEventRecord(e[0], null_mut()), "event");
        whole(Some((e[1], e[2])));
        ok(cudaEventRecord(e[3], null_mut()), "event");
        ok(cudaEventSynchronize(e[3]), "sync");
        let el = |a: usize, b: usize| {
            let mut t = 0f32;
            ok(cudaEventElapsedTime(&mut t, e[a], e[b]), "elapsed");
            t as f64
        };
        let ops = 2.0 * (N as f64).powi(3);
        println!("tensorhost: exact8: one product: remainders {:.4} ms, 8 INT8 products {:.4} ms, rebuild {:.4} ms, all {:.4} ms = {:.4} TFLOPS", el(0, 1), el(1, 2), el(2, 3), el(0, 3), ops / (el(0, 3) * 1e-3) / 1e12);

        // The measured one for ncu, alone between cudaProfilerStart/Stop.
        ok(cudaDeviceSynchronize(), "sync");
        ok(cudaProfilerStart(), "cudaProfilerStart");
        whole(None);
        ok(cudaDeviceSynchronize(), "the measured product");
        ok(cudaProfilerStop(), "cudaProfilerStop");
        println!("tensorhost: the measured product done");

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
                    if ev.len() - 1 >= launches {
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
            crate::report(&ev, n, "exact8");
        }
    }
}
