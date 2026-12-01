//! ncuhost: VO's hand-assembled kernels on NVIDIA's OWN driver (nvcuda.dll), for Nsight Compute.
//!
//! For each kernel asked (`--kernels sniper,ccommander,champion`, all three by default):
//! `vi0os cubin` packs it at the device addresses this program allocated (the kernels take no
//! parameters: the addresses are in the code), the cubin is loaded with cuModuleLoad, C is
//! filled with a poison word, the kernel is launched once and its results are compared with the
//! processor's (64 words, bit for bit). A wrong kernel STOPS the program. Then it is launched
//! `--launches` more times (default 1): those are the launches `ncu` should profile; each of them
//! lies between two GPU events, and the median of their times is printed (a sustained run when
//! there are many of them; not bench_stable, which runs on VO's driver).
//!
//!   ncuhost [--kernels LIST] [--launches N] [--vi0os PATH] [--dir DIR]
//!
//! Only NVIDIA's driver is used here; with the card disabled for VO, cuInit fails and nothing
//! is launched.

use std::ffi::{c_void, CString};
use std::process::Command;

type CuResult = i32;
type Dev = u64;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(lib: *mut c_void, name: *const u8) -> *mut c_void;
}

struct Cu {
    init: extern "system" fn(u32) -> CuResult,
    device_get: extern "system" fn(*mut i32, i32) -> CuResult,
    device_name: extern "system" fn(*mut u8, i32, i32) -> CuResult,
    driver_version: extern "system" fn(*mut i32) -> CuResult,
    ctx_create: extern "system" fn(*mut *mut c_void, u32, i32) -> CuResult,
    ctx_sync: extern "system" fn() -> CuResult,
    mem_alloc: extern "system" fn(*mut Dev, usize) -> CuResult,
    htod: extern "system" fn(Dev, *const c_void, usize) -> CuResult,
    dtoh: extern "system" fn(*mut c_void, Dev, usize) -> CuResult,
    memset32: extern "system" fn(Dev, u32, usize) -> CuResult,
    module_load: extern "system" fn(*mut *mut c_void, *const u8) -> CuResult,
    module_unload: extern "system" fn(*mut c_void) -> CuResult,
    get_function: extern "system" fn(*mut *mut c_void, *mut c_void, *const u8) -> CuResult,
    #[allow(clippy::type_complexity)]
    launch: extern "system" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CuResult,
    error_name: extern "system" fn(CuResult, *mut *const u8) -> CuResult,
    func_set_attribute: extern "system" fn(*mut c_void, i32, i32) -> CuResult,
    event_create: extern "system" fn(*mut *mut c_void, u32) -> CuResult,
    event_record: extern "system" fn(*mut c_void, *mut c_void) -> CuResult,
    event_sync: extern "system" fn(*mut c_void) -> CuResult,
    event_query: extern "system" fn(*mut c_void) -> CuResult,
    event_elapsed: extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> CuResult,
    ctx_set_limit: extern "system" fn(i32, usize) -> CuResult,
    ctx_get_limit: extern "system" fn(*mut usize, i32) -> CuResult,
    device_attribute: extern "system" fn(*mut i32, i32, i32) -> CuResult,
}

fn load() -> Result<Cu, String> {
    unsafe {
        let lib = LoadLibraryA(b"nvcuda.dll\0".as_ptr());
        if lib.is_null() {
            return Err("nvcuda.dll (NVIDIA's driver) is not found".into());
        }
        macro_rules! f {
            ($n:expr) => {{
                let p = GetProcAddress(lib, concat!($n, "\0").as_ptr());
                if p.is_null() {
                    return Err(format!("nvcuda.dll has no {}", $n));
                }
                std::mem::transmute(p)
            }};
        }
        Ok(Cu {
            init: f!("cuInit"),
            device_get: f!("cuDeviceGet"),
            device_name: f!("cuDeviceGetName"),
            driver_version: f!("cuDriverGetVersion"),
            ctx_create: f!("cuCtxCreate_v2"),
            ctx_sync: f!("cuCtxSynchronize"),
            mem_alloc: f!("cuMemAlloc_v2"),
            htod: f!("cuMemcpyHtoD_v2"),
            dtoh: f!("cuMemcpyDtoH_v2"),
            memset32: f!("cuMemsetD32_v2"),
            module_load: f!("cuModuleLoad"),
            module_unload: f!("cuModuleUnload"),
            get_function: f!("cuModuleGetFunction"),
            launch: f!("cuLaunchKernel"),
            error_name: f!("cuGetErrorName"),
            func_set_attribute: f!("cuFuncSetAttribute"),
            event_create: f!("cuEventCreate"),
            event_record: f!("cuEventRecord"),
            event_sync: f!("cuEventSynchronize"),
            event_query: f!("cuEventQuery"),
            event_elapsed: f!("cuEventElapsedTime"),
            ctx_set_limit: f!("cuCtxSetLimit"),
            ctx_get_limit: f!("cuCtxGetLimit"),
            device_attribute: f!("cuDeviceGetAttribute"),
        })
    }
}

fn check(cu: &Cu, what: &str, r: CuResult) -> Result<(), String> {
    if r == 0 {
        return Ok(());
    }
    let mut p: *const u8 = std::ptr::null();
    (cu.error_name)(r, &mut p);
    let name = if p.is_null() { String::from("?") } else { unsafe { std::ffi::CStr::from_ptr(p as *const std::ffi::c_char) }.to_string_lossy().into_owned() };
    Err(format!("{what}: CUDA error {r} ({name})"))
}

/// The matrices' side: --n N (default 8192, the champion's size; 2026-12-01 for the release's
/// 4096 and 16384 runs).
fn side() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let a: Vec<String> = std::env::args().collect();
        a.iter().position(|x| x == "--n").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8192)
    })
}
fn bytes() -> usize {
    (4 * side() * side()) as usize
}

// The same values as VO's interpreter tests (crates/vi0-arch/tests/sim_sniper.rs).
fn value(i: u64, salt: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1) ^ salt;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x as f32 / u32::MAX as f32) * 4.0 - 2.0
}

/// 256 MiB at a 16-byte multiple that passes no 4 GiB boundary (the kernels' address rule):
/// 512 MiB allocated, the window taken from its start or from the boundary inside it.
fn window(cu: &Cu) -> Result<Dev, String> {
    let mut base: Dev = 0;
    check(cu, "cuMemAlloc (512 MiB)", (cu.mem_alloc)(&mut base, 2 * bytes()))?;
    Ok(if (base & 0xFFFF_FFFF) + bytes() as u64 <= 1 << 32 { base } else { (base | 0xFFFF_FFFF) + 1 })
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ncuhost: STOPPED: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let kernels: Vec<String> = opt("--kernels").unwrap_or_else(|| "sniper,ccommander,champion".into()).split(',').map(String::from).collect();
    let launches: u32 = opt("--launches").and_then(|v| v.parse().ok()).unwrap_or(1);
    // --cubin-args "...": more arguments for vi0os cubin (e.g. "--warps 12").
    let extra: Vec<String> = opt("--cubin-args").map(|v| v.split_whitespace().map(String::from).collect()).unwrap_or_default();
    // --carveout P: the shared-memory carveout asked for VO's kernels, in % of the most (100).
    let carveout: i32 = opt("--carveout").and_then(|v| v.parse().ok()).unwrap_or(100);
    let vi0os = opt("--vi0os").unwrap_or_else(|| "target\\release\\vi0os.exe".into());
    let dir = opt("--dir").unwrap_or_else(|| std::env::temp_dir().join("ncuhost").to_string_lossy().into_owned());
    std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;

    let cu = load()?;
    check(&cu, "cuInit", (cu.init)(0))?;
    let mut ver = 0;
    (cu.driver_version)(&mut ver);
    let mut dev = 0;
    check(&cu, "cuDeviceGet", (cu.device_get)(&mut dev, 0))?;
    let mut name = [0u8; 128];
    (cu.device_name)(name.as_mut_ptr(), 128, dev);
    let name = String::from_utf8_lossy(&name[..name.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned();
    println!("ncuhost: device 0 = {name}, CUDA driver API {}.{}", ver / 1000, ver % 1000 / 10);
    let mut ctx = std::ptr::null_mut();
    check(&cu, "cuCtxCreate", (cu.ctx_create)(&mut ctx, 0, dev))?;
    // --l2-setaside max|BYTES (2026-11-30, the clock fix 1): the context's L2 set-aside for
    // persisting accesses, cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06) as the CUDA
    // Programming Guide 4.15 "L2 Cache Control" sets it with cudaDeviceSetLimit; at most
    // CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE (108) (cuda.h, CUDA 12.4). The guide
    // states no default and nothing about PTX L2::evict_last; UNVERIFIED whether the kernels'
    // evict_last lines use the set-aside (the test is ncu's DRAM bytes). It lives with this
    // process's context; no clock and no power limit is touched. MEASURED 2026-11-30 (20976,
    // occ-20261130-162547): the default set-aside was 7077888 bytes, not 0; with the most
    // (25952256) DRAM read rose 4.422 -> 4.891 GB, L2 hit 84.06 -> 85.33 %, 22.0255 TFLOPS.
    if let Some(v) = opt("--l2-setaside") {
        let mut most = 0i32;
        check(&cu, "cuDeviceGetAttribute(MAX_PERSISTING_L2_CACHE_SIZE)", (cu.device_attribute)(&mut most, 108, dev))?;
        let want: usize = if v == "max" { most as usize } else { v.parse().map_err(|_| format!("--l2-setaside {v}: bytes or max"))? };
        let mut before = 0usize;
        check(&cu, "cuCtxGetLimit", (cu.ctx_get_limit)(&mut before, 0x06))?;
        check(&cu, "cuCtxSetLimit(PERSISTING_L2_CACHE_SIZE)", (cu.ctx_set_limit)(0x06, want.min(most as usize)))?;
        let mut now = 0usize;
        check(&cu, "cuCtxGetLimit", (cu.ctx_get_limit)(&mut now, 0x06))?;
        println!("ncuhost: L2 set-aside for persisting accesses {before} -> {now} bytes (the most {most})");
    }

    let (a, b, c) = (window(&cu)?, window(&cu)?, window(&cu)?);
    println!("ncuhost: A at {a:#x}, B at {b:#x}, C at {c:#x} (each {} x {} floats)", side(), side());
    let (mut ha, mut hb) = (Vec::new(), Vec::new());
    if kernels.iter().any(|k| k != "champion") {
        // --fill ones (2026-11-30, the energy split): every word of A and B 1.0 instead of the
        // hashed values, to measure what the data's toggling costs; the check is against the
        // processor's sum of the same inputs (8192.0 everywhere).
        let ones = opt("--fill").as_deref() == Some("ones");
        ha = (0..side() * side()).map(|i| if ones { 1.0 } else { value(i, 0x1111) }).collect::<Vec<f32>>();
        hb = (0..side() * side()).map(|i| if ones { 1.0 } else { value(i, 0x2222) }).collect::<Vec<f32>>();
        if ones {
            println!("ncuhost: A and B are all 1.0 (--fill ones)");
        }
        check(&cu, "A to the card", (cu.htod)(a, ha.as_ptr() as *const c_void, bytes()))?;
        check(&cu, "B to the card", (cu.htod)(b, hb.as_ptr() as *const c_void, bytes()))?;
    }
    // The words checked: fixed corners and 58 more from a fixed sequence.
    let mut places: Vec<u64> = vec![0, 1, side() - 1, side(), side() * side() / 2 + 7, side() * side() - 1];
    let mut seed = 0x9E37_79B9u32;
    // --check N: how many words are checked (default 64).
    let checks: usize = opt("--check").and_then(|v| v.parse().ok()).unwrap_or(64);
    while places.len() < checks {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        places.push((seed as u64 * 0x1_0001) % (side() * side()));
    }

    for k in &kernels {
        let file = format!("{dir}\\{k}.cubin");
        let mut cmd = Command::new(&vi0os);
        cmd.args(["cubin", k, "--c", &format!("{c:x}"), "--out", &file, "--n", &side().to_string()]);
        if k != "champion" {
            cmd.args(["--a", &format!("{a:x}"), "--b", &format!("{b:x}")]);
        }
        // The champion takes --cubin-args too (2026-11-30: --bankprobe N); none are given otherwise.
        cmd.args(&extra);
        let out = cmd.output().map_err(|e| format!("{vi0os}: {e}"))?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        if !out.status.success() {
            return Err(format!("vi0os cubin {k}: {}", String::from_utf8_lossy(&out.stderr)));
        }
        print!("{text}");
        let launch_line = text.lines().find(|l| l.starts_with("launch: ")).ok_or("vi0os cubin printed no launch line")?;
        let w: Vec<&str> = launch_line.split_whitespace().collect();
        let func_name = w[1];
        let n = |i: usize| w[i].parse::<u32>().unwrap();
        let (grid, block) = ([n(3), n(4), n(5)], [n(7), n(8), n(9)]);
        // "... dynamic shared N": shared memory given at launch (above 48 KB it must be allowed first).
        let dynamic: u32 = launch_line.split(" dynamic shared ").nth(1).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        let expect = text.lines().find_map(|l| l.strip_prefix("expect: ")).map(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap());

        let mut module = std::ptr::null_mut();
        let cfile = CString::new(file.clone()).unwrap();
        check(&cu, &format!("cuModuleLoad {file}"), (cu.module_load)(&mut module, cfile.as_ptr() as *const u8))?;
        let mut func = std::ptr::null_mut();
        let cname = CString::new(func_name).unwrap();
        check(&cu, &format!("cuModuleGetFunction {func_name}"), (cu.get_function)(&mut func, module, cname.as_ptr() as *const u8))?;
        // The most shared memory an SM can give (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
        // = 9, 100 %), so that the blocks the registers allow also fit their shared memory.
        if k != "champion" {
            check(&cu, "cuFuncSetAttribute (carveout)", (cu.func_set_attribute)(func, 9, carveout))?;
            println!("ncuhost: {func_name}: shared-memory carveout asked: {carveout} %");
        }
        if dynamic > 0 {
            // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8.
            check(&cu, "cuFuncSetAttribute (dynamic shared memory)", (cu.func_set_attribute)(func, 8, dynamic as i32))?;
            println!("ncuhost: {func_name}: dynamic shared memory {dynamic} bytes");
        }
        let go = |what: &str| -> Result<(), String> {
            check(&cu, what, (cu.launch)(func, grid[0], grid[1], grid[2], block[0], block[1], block[2], dynamic, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()))?;
            check(&cu, what, (cu.ctx_sync)())
        };
        check(&cu, "poison C", (cu.memset32)(c, 0x7FBA_DBAD, (side() * side()) as usize))?;
        // The block-tile counter of persistent kernels, right after C (it wraps back to 0 after
        // each launch; zeroed once here).
        check(&cu, "the counter after C", (cu.memset32)(c + bytes() as u64, 0, 4))?;
        go(&format!("{func_name}: the checking launch"))?;
        let mut bad = Vec::new();
        for &p in &places {
            let mut got = 0u32;
            check(&cu, "C from the card", (cu.dtoh)(&mut got as *mut u32 as *mut c_void, c + 4 * p, 4))?;
            let want = match expect {
                Some(w) => w,
                None => {
                    let (row, col) = (p / side(), p % side());
                    let mut acc = 0.0f32;
                    for j in 0..side() {
                        acc = ha[(row * side() + j) as usize].mul_add(hb[(j * side() + col) as usize], acc);
                    }
                    acc.to_bits()
                }
            };
            if got != want {
                bad.push(format!("word {p}: {got:#010x}, the processor's {want:#010x}"));
            }
        }
        if !bad.is_empty() {
            return Err(format!("{func_name} is WRONG ({} of {}): {}", bad.len(), places.len(), bad[..bad.len().min(4)].join("; ")));
        }
        println!("ncuhost: {func_name}: RIGHT, {} of {} words bit for bit the processor's", places.len(), places.len());
        // --save-c FILE: the checking launch's whole C (8192 x 8192 f32, row-major, little-endian
        // bytes as the card holds them) to FILE, for a golden answer.
        if let Some(path) = opt("--save-c") {
            let mut all = vec![0u8; bytes()];
            check(&cu, "C from the card", (cu.dtoh)(all.as_mut_ptr() as *mut c_void, c, bytes()))?;
            std::fs::write(&path, &all).map_err(|e| format!("{path}: {e}"))?;
            println!("ncuhost: {func_name}: C saved to {path} ({} bytes)", bytes());
        }
        // --repeat-check N: N more launches, each one's whole C against the checking launch's (the
        // kernel is deterministic: every word must be the same); the differing words to
        // DIR\repeat-<kernel>.txt (launch, word index, got, first), at most 100000.
        if let Some(rep) = opt("--repeat-check").and_then(|v| v.parse::<u32>().ok()) {
            let mut first = vec![0u32; (side() * side()) as usize];
            check(&cu, "C from the card", (cu.dtoh)(first.as_mut_ptr() as *mut c_void, c, bytes()))?;
            let mut now = vec![0u32; (side() * side()) as usize];
            let mut lines = Vec::new();
            let mut total = 0u64;
            for r in 1..=rep {
                check(&cu, "poison C", (cu.memset32)(c, 0x7FBA_DBAD, (side() * side()) as usize))?;
                go(&format!("{func_name}: repeat {r}"))?;
                check(&cu, "C from the card", (cu.dtoh)(now.as_mut_ptr() as *mut c_void, c, bytes()))?;
                let mut diff = 0u64;
                for i in 0..now.len() {
                    if now[i] != first[i] {
                        diff += 1;
                        if lines.len() < 100_000 {
                            lines.push(format!("{r} {i} {:#010x} {:#010x}", now[i], first[i]));
                        }
                    }
                }
                total += diff;
                println!("ncuhost: {func_name}: repeat {r}: {diff} of {} words differ from the checking launch", now.len());
            }
            let file = format!("{dir}\\repeat-{k}.txt");
            std::fs::write(&file, lines.join("\n")).map_err(|e| format!("{file}: {e}"))?;
            println!("ncuhost: {func_name}: repeat check: {total} differing words in {rep} launches; the first {} in {file}", lines.len());
        }
        // The more launches back to back, each between two GPU timestamps (events on the default
        // stream); the median of their times, and the teraflops from it.
        // --seconds S (2026-12-01, the release runs): launch back to back until the GPU events say S
        // seconds of launches are done (the newest finished event, looked at without waiting), as
        // tools/tcprobe tcgemm; otherwise the fixed --launches.
        let seconds: f64 = opt("--seconds").and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let mut evs: Vec<*mut c_void> = Vec::new();
        let mut e0 = std::ptr::null_mut();
        check(&cu, "cuEventCreate", (cu.event_create)(&mut e0, 0))?;
        evs.push(e0);
        check(&cu, "cuEventRecord", (cu.event_record)(evs[0], std::ptr::null_mut()))?;
        let mut done = 0usize;
        loop {
            if seconds <= 0.0 && evs.len() > launches as usize {
                break;
            }
            let mut e = std::ptr::null_mut();
            check(&cu, "cuEventCreate", (cu.event_create)(&mut e, 0))?;
            check(&cu, &format!("{func_name}: launch {}", evs.len()), (cu.launch)(func, grid[0], grid[1], grid[2], block[0], block[1], block[2], dynamic, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()))?;
            check(&cu, "cuEventRecord", (cu.event_record)(e, std::ptr::null_mut()))?;
            evs.push(e);
            if seconds > 0.0 {
                let before = done;
                while done + 1 < evs.len() && (cu.event_query)(evs[done + 1]) == 0 {
                    done += 1;
                }
                if done > before {
                    let mut t = 0f32;
                    check(&cu, "cuEventElapsedTime", (cu.event_elapsed)(&mut t, evs[0], evs[done]))?;
                    if t as f64 >= seconds * 1e3 {
                        break;
                    }
                }
            }
        }
        let launches = (evs.len() - 1) as u32;
        check(&cu, "cuEventSynchronize", (cu.event_sync)(evs[launches as usize]))?;
        let mut ms: Vec<f32> = Vec::new();
        for i in 0..launches as usize {
            let mut t = 0f32;
            check(&cu, "cuEventElapsedTime", (cu.event_elapsed)(&mut t, evs[i], evs[i + 1]))?;
            ms.push(t);
        }
        println!("ncuhost: {func_name}: {launches} more launch(es) done");
        if !ms.is_empty() {
            let mut sorted = ms.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = sorted[sorted.len() / 2] as f64;
            // A matmul does 2 x 8192^3 operations; the champion 8192^2 threads x 1024 x 16 x 2.
            let ops: f64 = if expect.is_some() { 8192.0 * 8192.0 * 1024.0 * 16.0 * 2.0 } else { 2.0 * (side() as f64).powi(3) };
            println!("ncuhost: {func_name}: launch times (GPU events) median {median:.4} ms, lowest {:.4}, highest {:.4}, all {launches}; teraflops at the median {:.4}", sorted[0], sorted[sorted.len() - 1], ops / (median * 1e-3) / 1e12);
            // The mean (2026-11-30, the stable run): all launches' operations over their summed time.
            let total: f64 = ms.iter().map(|&t| t as f64).sum();
            println!("ncuhost: {func_name}: all {launches} launches in {total:.1} ms (GPU events, summed), mean {:.4} ms; teraflops over all of them {:.4}", total / launches as f64, ops * launches as f64 / (total * 1e-3) / 1e12);
        }
        (cu.module_unload)(module);
    }
    Ok(())
}
