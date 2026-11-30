//! T3 (docs/TENSOR.md): one warp runs one IMMA.16832.S8.S8 of our encoder (vi0_arch::exacttc), on
//! NVIDIA's driver. Each thread loads its A (4 words), B (2) and C (4) fragments, runs the IMMA and
//! stores its 4 D words. The host packs the fragments and reads D back by the layout below, and
//! compares D with the CPU's A B + C (16 x 8, int8 x int8 into int32).
//!
//! The PTX ISA's fragment layout for mma.m16n8k32 .s8, written from memory and VERIFIED by this
//! probe on the RTX 4070 (2026-12-01: 128 of 128 words right, 21 of 21 runs, logs/tcprobe/t3.txt). g = lane / 4, t = lane % 4:
//! - A (16 x 32, row): word 0 = row g, columns 4t .. 4t+3; word 1 = row g+8, the same columns;
//!   word 2 = row g, columns 16+4t ..; word 3 = row g+8, columns 16+4t .. (byte 0 = the first column);
//! - B (32 x 8, col): word 0 = column g, rows 4t .. 4t+3; word 1 = column g, rows 16+4t ..;
//! - C, D (16 x 8): words 0, 1 = row g, columns 2t, 2t+1; words 2, 3 = row g+8, the same columns.
//! UNVERIFIED too: IMMA's latency. Four NOPs of delay 15 stand between the IMMA and the stores.
use std::ffi::{c_void, CString};
use vi0_arch::sm70sched::Kind;
use vi0_arch::{cubin, exacttc, sm70, sm70ops, sm70sched};

extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, size: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetLastError() -> i32;
    fn cuModuleLoadData(m: *mut *mut c_void, image: *const c_void) -> i32;
    fn cuModuleGetFunction(f: *mut *mut c_void, m: *mut c_void, name: *const i8) -> i32;
    fn cuLaunchKernel(f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void) -> i32;
    fn cuCtxSynchronize() -> i32;
}

fn ok(r: i32, what: &str) {
    if r != 0 {
        eprintln!("tcprobe: {what} failed ({r})");
        std::process::exit(1);
    }
}

fn rnd(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed >> 8
}

fn die(m: String) -> ! {
    eprintln!("tcprobe: encode: {m}");
    std::process::exit(1)
}

fn main() {
    // The inputs: A 16 x 32 and B 32 x 8 int8 (all of -128 .. 127 can occur), C 16 x 8 int32.
    let mut seed: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0x1234_5678);
    let a: Vec<i8> = (0..16 * 32).map(|_| rnd(&mut seed) as u8 as i8).collect();
    let b: Vec<i8> = (0..32 * 8).map(|_| rnd(&mut seed) as u8 as i8).collect();
    let c: Vec<i32> = (0..16 * 8).map(|_| (rnd(&mut seed) as i32) - (1 << 23)).collect();
    let (mut fa, mut fb, mut fc) = (vec![0u32; 32 * 4], vec![0u32; 32 * 2], vec![0u32; 32 * 4]);
    let bytes = |v: [i8; 4]| u32::from_le_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]);
    for lane in 0..32 {
        let (g, t) = (lane / 4, lane % 4);
        for w in 0..4 {
            let row = g + if w % 2 == 1 { 8 } else { 0 };
            let col0 = 4 * t + if w >= 2 { 16 } else { 0 };
            fa[lane * 4 + w] = bytes([0, 1, 2, 3].map(|i| a[row * 32 + col0 + i]));
        }
        for w in 0..2 {
            let row0 = 4 * t + if w == 1 { 16 } else { 0 };
            fb[lane * 2 + w] = bytes([0, 1, 2, 3].map(|i| b[(row0 + i) * 8 + g]));
        }
        for w in 0..4 {
            let (row, col) = (g + if w >= 2 { 8 } else { 0 }, 2 * t + w % 2);
            fc[lane * 4 + w] = c[row * 8 + col] as u32;
        }
    }
    unsafe {
        let mut buf = std::ptr::null_mut();
        ok(cudaMalloc(&mut buf, 2048), "cudaMalloc");
        let base = buf as u64;
        if (base & 0xFFFF_FFFF) + 2048 > 1 << 32 {
            eprintln!("tcprobe: the buffer crosses a 4 GB line; the kernel adds without a carry");
            std::process::exit(1);
        }
        let (pa, pb, pc, pd) = (base, base + 512, base + 768, base + 1280);
        ok(cudaMemcpy(pa as *mut c_void, fa.as_ptr() as *const c_void, 512, 1), "copy A");
        ok(cudaMemcpy(pb as *mut c_void, fb.as_ptr() as *const c_void, 256, 1), "copy B");
        ok(cudaMemcpy(pc as *mut c_void, fc.as_ptr() as *const c_void, 512, 1), "copy C");
        ok(cudaMemcpy(pd as *mut c_void, vec![0xA5A5_A5A5u32; 128].as_ptr() as *const c_void, 512, 1), "poison D");

        // The kernel.
        let s = |x: Result<sm70::Inst, sm70ops::Error>| x.unwrap_or_else(|e| die(format!("{e:?}")));
        let s0 = |x: Result<sm70::Inst, sm70::Error>| x.unwrap_or_else(|e| die(format!("{e:?}")));
        let mut code: Vec<(sm70::Inst, Kind)> = vec![];
        code.push((s(sm70ops::s2r(0, sm70ops::SV_TID_X)), Kind::Fixed));
        code.push((s(sm70ops::shl_imm(2, 0, 4)), Kind::Fixed)); // tid * 16
        code.push((s(sm70ops::shl_imm(3, 0, 3)), Kind::Fixed)); // tid * 8
        for (lo, addr, off) in [(20u8, pa, 2u8), (22, pb, 3), (24, pc, 2), (26, pd, 2)] {
            code.push((s0(sm70::mov_imm(lo, addr as u32)), Kind::Fixed));
            code.push((s0(sm70::mov_imm(lo + 1, (addr >> 32) as u32)), Kind::Fixed));
            code.push((s(sm70ops::iadd3(lo, lo, off)), Kind::Fixed));
        }
        for w in 0..4u8 {
            code.push((s(sm70ops::load_global_32(4 + w, 20, 4 * w as i32)), Kind::Load));
        }
        for w in 0..2u8 {
            code.push((s(sm70ops::load_global_32(8 + w, 22, 4 * w as i32)), Kind::Load));
        }
        for w in 0..4u8 {
            code.push((s(sm70ops::load_global_32(12 + w, 24, 4 * w as i32)), Kind::Load));
        }
        let imma = exacttc::imma_16832_s8(16, 4, 8, 12, false, 0).unwrap_or_else(|e| die(format!("{e}")));
        code.push((imma, Kind::Fixed));
        for _ in 0..4 {
            code.push((sm70::nop(), Kind::Nop));
        }
        for w in 0..4u8 {
            code.push((sm70::nop(), Kind::Nop));
            code.push((s0(sm70::store_global_32(26, 16 + w, 4 * w as i32)), Kind::Store));
        }
        code.push((sm70::exit(), Kind::Exit));
        let deps = sm70sched::serial(&code.iter().map(|x| x.1).collect::<Vec<_>>());
        let mut words: Vec<u32> = vec![];
        for ((mut inst, _), d) in code.into_iter().zip(deps) {
            sm70sched::apply(&mut inst, &d).unwrap();
            words.extend_from_slice(&inst);
        }
        let k = cubin::Kernel { name: "tcprobe", words: &words, registers: 32, shared_bytes: 0, threads: [32, 1, 1], barriers: 0 };
        let image = cubin::pack(&k).unwrap_or_else(|e| die(format!("cubin: {e}")));
        println!("tcprobe: {}", cubin::describe(&k));
        let (mut m, mut f) = (std::ptr::null_mut(), std::ptr::null_mut());
        ok(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void), "cuModuleLoadData");
        ok(cuModuleGetFunction(&mut f, m, CString::new("tcprobe").unwrap().as_ptr()), "cuModuleGetFunction");
        ok(cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()), "cuLaunchKernel");
        ok(cuCtxSynchronize(), "the kernel");
        ok(cudaDeviceSynchronize(), "sync");
        ok(cudaGetLastError(), "last error");
        let mut fd = vec![0u32; 128];
        ok(cudaMemcpy(fd.as_mut_ptr() as *mut c_void, pd as *const c_void, 512, 2), "D from the card");

        // D by the layout, against the CPU.
        let mut right = 0;
        let mut first_bad = None;
        for lane in 0..32 {
            let (g, t) = (lane / 4, lane % 4);
            for w in 0..4 {
                let (row, col) = (g + if w >= 2 { 8 } else { 0 }, 2 * t + w % 2);
                let want: i32 = c[row * 8 + col] + (0..32).map(|k| a[row * 32 + k] as i32 * b[k * 8 + col] as i32).sum::<i32>();
                if fd[lane * 4 + w] as i32 == want {
                    right += 1;
                } else if first_bad.is_none() {
                    first_bad = Some(format!("lane {lane} word {w} (row {row}, col {col}): card {}, CPU {want}", fd[lane * 4 + w] as i32));
                }
            }
        }
        println!("tcprobe: D: {right} of 128 words equal the CPU's A B + C by the assumed layout{}", first_bad.map(|b| format!("; first that is not: {b}")).unwrap_or_default());
    }
}
