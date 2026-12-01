//! T6 (docs/TENSOR.md): the exact FP32 product with our own kernels around the INT8 products of
//! `exacttc::gemm2`. Nuome's construction (Nuome src/golden_tensor.rs, S5) with this modulus set.
//!
//! The inputs' class: every input x 2^23 is an integer in [-2^24, 2^24] (the golden inputs;
//! Nuome checked all 134217728). Version 1 runs the VO way: every instruction serial
//! (sm70sched::serial), a NOP before every store.
//!
//! **The moduli:** 256, 253, 251, 247, 241, 239, 233, 229.
//! - They are pairwise coprime and P = 2^63.42.
//! - |exact sum| <= 8192 x 2^48 = 2^61, and 2^62 < P < 2^64.
//! - 255 is left out (it was in the first set) so that no remainder needs a fix, as follows.
//!
//! **The remainders** (`residues`): s = x 2^23 (exact). For each p:
//! - q = RN(s invp) by FFMA(s, invp, 1.5 2^23) - 1.5 2^23 (|s invp| < 2^22, so the magic
//!   constant rounds to an integer), and r = FFMA(q, -p, s), exact because |r| is small.
//! - Bound: |s invp - s / p| <= 2^24 |invp - 1 / p| <= 1 / p, so |s / p - q| <= 1/2 + 1/p and
//!   |r| <= p/2 + 1. For p <= 253 that is |r| <= 127: an int8.
//! - For 256 the byte is r mod 256 whatever r is.
//! - The byte: the low 8 bits of the bits of r + 1.5 2^23 (two's complement for |r| < 2^22).
//!
//! **The rebuild** (`rebuild`), CRT with the basis E_i = (P / p_i) ((P / p_i)^-1 mod p_i):
//! - c_i (int32, |c_i| <= 8192 x 128^2 = 2^27) is first made non-negative, c' = c + p 2^20
//!   (< 3 2^27), then small: v = (c' >> 14)(16384 mod p) + (c' & 16383), 0 <= v < 2^23, exact in f32.
//! - Then r' = v + p - RN(v invp) p, in [p/2 - 1, 3p/2 + 1], positive.
//! - X = sum r'_i E_i (mod 2^64, IMAD.WIDE.U32 and the carry chain ptxas uses).
//! - k = round(sum r'_i f_i) with f_i = E_i / P in f32 (FFMA). The true sum over P is k + s/P with
//!   |s / P| <= 2^61 / P < 0.19, and the f32 error is far below 0.3, so k is exact.
//! - s = X + k (2^64 - P) mod 2^64 is the exact signed sum (|s| <= 2^61 < 2^63).
//! - The word is I2F.S64(s) (round to nearest even, once) x 2^-46 (exact: the result is normal).
use crate::exacttc::{i2f_s64, i2fp_f32_s32, iadd3_carry, imad_wide_u32_imm, imad_x_carry, Gemm1};
use crate::sm70::Inst;
use crate::{sm70, sm70bits, sm70fp, sm70ops, sm70sched};
use alloc::{format, string::String, vec::Vec};

pub const MODULI: [u32; 8] = [256, 253, 251, 247, 241, 239, 233, 229];
const MAGIC: u32 = 0x4B40_0000; // 1.5 x 2^23
const NEG_MAGIC: u32 = 0xCB40_0000;
const TWO23: u32 = 0x4B00_0000;
const TWO_M46: u32 = 0x2880_0000; // 2^-46

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The constants: P, E_i, f_i, 2^64 - P.
pub struct Crt {
    pub p: u128,
    pub e: [u64; 8],
    pub f: [f32; 8],
    pub np: u64,
}

pub fn crt() -> Crt {
    let p: u128 = MODULI.iter().map(|&m| m as u128).product();
    for i in 0..8 {
        for j in i + 1..8 {
            assert_eq!(gcd(MODULI[i] as u128, MODULI[j] as u128), 1);
        }
    }
    assert!(p > 2u128 << 61 && p < 1u128 << 64);
    let mut e = [0u64; 8];
    let mut f = [0f32; 8];
    for i in 0..8 {
        let mi = MODULI[i] as u128;
        let q = p / mi;
        let inv = (1..mi).find(|&x| (q % mi) * x % mi == 1).unwrap();
        e[i] = (q * inv % p) as u64;
        f[i] = (e[i] as f64 / p as f64) as f32;
    }
    Crt { p, e, f, np: ((1u128 << 64) - p) as u64 }
}

fn fe(e: &dyn core::fmt::Debug) -> String {
    format!("{e:?}")
}

fn window(what: &str, addr: u64, bytes: u64) -> Result<(), String> {
    if (addr & 0xFFFF_FFFF) + bytes > 1 << 32 {
        return Err(format!("{what} at {addr:#x} + {bytes} bytes crosses a 4 GB line"));
    }
    Ok(())
}

/// What the T6 kernels are built with; each field is one fix (docs/TENSOR.md, T6 next ten).
#[derive(Clone, Copy, Debug, Default)]
pub struct Opt6 {
    /// Fix 1: sm70timed's scheduling (NAK's non-serial path, T6's instructions described by
    /// exacttc::uses) instead of serial. A NOP before every store either way.
    pub timed: bool,
    /// Fix 2: 128-bit loads and stores. residues: 16 values a thread (A: 4 LDG.128; B: 16 values
    /// down a column), one STG.128 a plane. rebuild: 4 words a thread, an LDG.128 a plane, one
    /// STG.128. LDG.128 is sm70bits::load_global's B128 form (only its type field differs from
    /// the B32 form that runs on the card); STG.128 has run on the card (sm70).
    pub wide: bool,
    /// Fix 3: the 4 bytes of a word packed by 3 PRMTs (exacttc::prmt_imm) instead of 10 AND / SHL / ADD.
    pub prmt: bool,
    /// Fix B2: 32 values a thread in the remainders (two STG.128 a plane: a whole 32-byte sector,
    /// where 16 values filled only half of one; Bt's stores are a column apart).
    pub vals32: bool,
}

/// Serial scheduling (VO's), a NOP before every store; or timed.
fn finish(code: Vec<(Inst, sm70sched::Kind)>, o: Opt6) -> Vec<u32> {
    if o.timed {
        let mut with: Vec<Inst> = Vec::new();
        for (i, k) in code {
            if k == sm70sched::Kind::Store {
                with.push(sm70::nop());
            }
            with.push(i);
        }
        crate::sm70timed::apply(&mut with).expect("timed scheduling");
        // Every barrier gets ptxas's own scheduling word back (delay 6, yield), as the master's
        // sm70sync::finish does: with sm70timed's delay 1, the next instruction ran before the
        // barrier held (residues_bt's first plane, 2026-12-01).
        crate::sm70sync::finish(&mut with).expect("barriers");
        return with.iter().flat_map(|i| i.iter().copied()).collect();
    }
    use sm70sched::Kind;
    let mut with: Vec<(Inst, Kind)> = Vec::new();
    for (i, k) in code {
        if k == Kind::Store {
            with.push((sm70::nop(), Kind::Nop));
        }
        with.push((i, k));
    }
    let deps = sm70sched::serial(&with.iter().map(|x| x.1).collect::<Vec<_>>());
    let mut w = Vec::new();
    for ((mut i, _), d) in with.into_iter().zip(deps) {
        sm70sched::apply(&mut i, &d).expect("deps");
        w.extend_from_slice(&i);
    }
    w
}

/// The remainders of one n x n FP32 matrix into 8 int8 planes (n^2 bytes each).
/// `transpose`: B, whose planes hold Bt[col][k] (4 k values a word); else A, row-major.
/// 256 threads a block, 4 values a thread.
pub fn residues(src: u64, planes: [u64; 8], n: u32, transpose: bool, o: Opt6) -> Result<Gemm1, String> {
    use sm70sched::Kind::{Fixed, Load, Store};
    if !n.is_power_of_two() || n < 1024 {
        return Err(format!("n {n}: a power of 2, at least 1024"));
    }
    window("source", src, 4 * n as u64 * n as u64)?;
    for (t, &p) in planes.iter().enumerate() {
        window(&format!("plane {t}"), p, n as u64 * n as u64)?;
    }
    let mut c: Vec<(Inst, sm70sched::Kind)> = Vec::new();
    macro_rules! p {
        ($x:expr, $k:expr) => {
            c.push(($x.map_err(|e| fe(&e))?, $k))
        };
    }
    let lg = n.trailing_zeros() as u8;
    let vals: u32 = if o.vals32 { 32 } else if o.wide { 16 } else { 4 };
    let lgv = vals.trailing_zeros() as u8;
    let vr = |i: u32| (64 + i) as u8; // the values (then s = value 2^23, in place)
    let br = |i: u32| if vals == 32 { (96 + i) as u8 } else { (84 + i) as u8 }; // their bytes (r + 1.5 2^23)
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X), Fixed);
    p!(sm70ops::s2r(1, sm70ops::SV_CTAID_X), Fixed);
    p!(sm70fp::imad_imm(2, 1, 256, 0), Fixed); // g = the thread's group of `vals` values
    p!(sm70::mov_imm(4, src as u32), Fixed);
    p!(sm70::mov_imm(5, (src >> 32) as u32), Fixed);
    if transpose {
        // col = g & (n - 1), kq = g >> lg: the values B[vals kq + i][col]; the words Bt[col][vals kq ..].
        p!(sm70bits::lop_imm(6, 2, n - 1, sm70bits::Logic::And), Fixed);
        p!(sm70bits::shr_imm(7, 2, lg, false), Fixed);
        p!(sm70fp::imad_imm(4, 7, 4 * vals * n, 4), Fixed);
        p!(sm70fp::imad_imm(4, 6, 4, 4), Fixed);
        for i in 0..vals {
            p!(sm70ops::load_global_32(vr(i), 4, (i * 4 * n) as i32), Load);
        }
        // the out bytes' offset: col n + vals kq
        p!(sm70ops::shl_imm(3, 7, lgv), Fixed);
        p!(sm70fp::imad_imm(3, 6, n, 3), Fixed);
    } else {
        p!(sm70fp::imad_imm(4, 2, 4 * vals, 4), Fixed);
        if o.wide || o.vals32 {
            for q in 0..vals / 4 {
                p!(sm70bits::load_global(vr(4 * q), 4, (16 * q) as i32, 4), Load);
            }
        } else {
            for i in 0..vals {
                p!(sm70ops::load_global_32(vr(i), 4, (4 * i) as i32), Load);
            }
        }
        p!(sm70ops::shl_imm(3, 2, lgv), Fixed);
    }
    for (t, &pl) in planes.iter().enumerate() {
        let r = 12 + 2 * t as u8;
        p!(sm70::mov_imm(r, pl as u32), Fixed);
        p!(sm70ops::iadd3(r, r, 3), Fixed);
        p!(sm70::mov_imm(r + 1, (pl >> 32) as u32), Fixed);
    }
    p!(sm70::mov_imm(30, TWO23), Fixed);
    p!(sm70::mov_imm(31, MAGIC), Fixed);
    p!(sm70::mov_imm(32, NEG_MAGIC), Fixed);
    for i in 0..vals {
        p!(sm70fp::fmul(vr(i), vr(i), 30), Fixed);
    }
    for (t, &m) in MODULI.iter().enumerate() {
        p!(sm70::mov_imm(33, (1.0f32 / m as f32).to_bits()), Fixed);
        p!(sm70::mov_imm(34, (-(m as f32)).to_bits()), Fixed);
        for i in 0..vals {
            p!(sm70fp::ffma(44, vr(i), 33, 31), Fixed);
            p!(sm70fp::fadd(44, 44, 32), Fixed);
            p!(sm70fp::ffma(45, 44, 34, vr(i)), Fixed);
            p!(sm70fp::fadd(br(i), 45, 31), Fixed);
        }
        for wv in 0..vals / 4 {
            let dst = (48 + wv) as u8; // the packed words R48 ..
            if o.prmt {
                let pe = |r: Result<Inst, crate::exacttc::Error>| r.map_err(|e| format!("{e}"));
                c.push((pe(crate::exacttc::prmt_imm(56, br(4 * wv), 0x40, br(4 * wv + 1), 0))?, Fixed));
                c.push((pe(crate::exacttc::prmt_imm(57, br(4 * wv + 2), 0x40, br(4 * wv + 3), 0))?, Fixed));
                c.push((pe(crate::exacttc::prmt_imm(dst, 56, 0x5410, 57, 0))?, Fixed));
                continue;
            }
            p!(sm70bits::lop_imm(dst, br(4 * wv), 0xFF, sm70bits::Logic::And), Fixed);
            for i in 1..4u32 {
                p!(sm70bits::lop_imm(56, br(4 * wv + i), 0xFF, sm70bits::Logic::And), Fixed);
                p!(sm70ops::shl_imm(56, 56, 8 * i as u8), Fixed);
                p!(sm70ops::iadd3(dst, dst, 56), Fixed);
            }
        }
        if vals == 32 {
            p!(sm70::store_global_128(12 + 2 * t as u8, 48, 0), Store);
            p!(sm70::store_global_128(12 + 2 * t as u8, 52, 16), Store);
        } else if o.wide {
            p!(sm70::store_global_128(12 + 2 * t as u8, 48, 0), Store);
        } else {
            p!(sm70::store_global_32(12 + 2 * t as u8, 48, 0), Store);
        }
    }
    c.push((sm70::exit(), sm70sched::Kind::Exit));
    let words = finish(c, o);
    Ok(Gemm1 { words, registers: if vals == 32 { 128 } else { 100 } + sm70::RESERVED_GPRS, grid: [n * n / vals / 256, 1, 1], block: [256, 1, 1] })
}

/// The rebuild of one n x n FP32 product from its 8 int32 planes (row-major), one word a thread.
pub fn rebuild(planes: [u64; 8], out: u64, n: u32, o: Opt6) -> Result<Gemm1, String> {
    rebuild_dbg(planes, out, n, None, o)
}

/// `dbg`: every thread stores its v, vf, r', X low and high of each modulus, then k's accumulator,
/// k, X low / high after k and the f32 word, 45 words at dbg + 4 * 45 * w (for finding a wrong step).
pub fn rebuild_dbg(planes: [u64; 8], out: u64, n: u32, dbg: Option<u64>, o: Opt6) -> Result<Gemm1, String> {
    use sm70sched::Kind::{Fixed, Load, Store};
    let k = crt();
    window("out", out, 4 * n as u64 * n as u64)?;
    for (t, &p) in planes.iter().enumerate() {
        window(&format!("sum plane {t}"), p, 4 * n as u64 * n as u64)?;
    }
    let mut c: Vec<(Inst, sm70sched::Kind)> = Vec::new();
    macro_rules! p {
        ($x:expr, $k:expr) => {
            c.push(($x.map_err(|e| fe(&e))?, $k))
        };
    }
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X), Fixed);
    p!(sm70ops::s2r(1, sm70ops::SV_CTAID_X), Fixed);
    p!(sm70fp::imad_imm(2, 1, 256, 0), Fixed); // w
    // words a thread: 4 with `wide` (not with dbg), else 1.
    let wpt: u32 = if o.wide && dbg.is_none() { 4 } else { 1 };
    p!(sm70ops::shl_imm(3, 2, 2 + wpt.trailing_zeros() as u8), Fixed); // the bytes before this thread's words
    for (t, &pl) in planes.iter().enumerate() {
        let r = 12 + 2 * t as u8;
        p!(sm70::mov_imm(r, pl as u32), Fixed);
        p!(sm70ops::iadd3(r, r, 3), Fixed);
        p!(sm70::mov_imm(r + 1, (pl >> 32) as u32), Fixed);
    }
    p!(sm70::mov_imm(28, out as u32), Fixed);
    p!(sm70ops::iadd3(28, 28, 3), Fixed);
    p!(sm70::mov_imm(29, (out >> 32) as u32), Fixed);
    if let Some(d) = dbg {
        p!(sm70::mov_imm(62, d as u32), Fixed);
        p!(sm70fp::imad_imm(62, 2, 180, 62), Fixed);
        p!(sm70::mov_imm(63, (d >> 32) as u32), Fixed);
    }
    p!(sm70::mov_imm(30, MAGIC), Fixed);
    p!(sm70::mov_imm(31, NEG_MAGIC), Fixed);
    let w = |r: Result<Inst, crate::exacttc::Error>| r.map_err(|e| format!("{e}"));
    // With `wide`: the 8 planes' 4 words each, R64 + 4 t + j.
    if wpt == 4 {
        for t in 0..8u8 {
            p!(sm70bits::load_global(64 + 4 * t, 12 + 2 * t, 0, 4), Load);
        }
    }
    for j in 0..wpt {
        p!(sm70::mov_imm(32, 0), Fixed); // k accumulator (0.0)
        p!(sm70::mov_imm(34, 0), Fixed); // X low
        p!(sm70::mov_imm(35, 0), Fixed); // X high
        for (t, &m) in MODULI.iter().enumerate() {
            let cr = if wpt == 4 { 64 + 4 * t as u8 + j as u8 } else { 40 };
            if wpt == 1 {
                p!(sm70ops::load_global_32(40, 12 + 2 * t as u8, 0), Load);
            }
            // c' = c + p 2^20 >= 0 (|c| <= 2^27 < 229 2^20), the same mod p; then a logical shift
            // (sm70bits::shr_imm's signed form gave a logical shift on the card, T6 2026-12-01).
            p!(sm70ops::iadd3_imm(cr, cr, m << 20), Fixed);
            p!(sm70bits::shr_imm(41, cr, 14, false), Fixed);
            p!(sm70bits::lop_imm(42, cr, 0x3FFF, sm70bits::Logic::And), Fixed);
            p!(sm70fp::imad_imm(43, 41, 16384 % m, 42), Fixed);
            c.push((w(i2fp_f32_s32(44, 43, 0))?, Fixed));
            p!(sm70::mov_imm(50, (1.0f32 / m as f32).to_bits()), Fixed);
            p!(sm70::mov_imm(51, (-(m as f32)).to_bits()), Fixed);
            p!(sm70::mov_imm(52, (m as f32).to_bits()), Fixed);
            p!(sm70::mov_imm(53, k.f[t].to_bits()), Fixed);
            p!(sm70fp::ffma(45, 44, 50, 30), Fixed);
            p!(sm70fp::fadd(45, 45, 31), Fixed);
            p!(sm70fp::fadd(46, 44, 52), Fixed);
            p!(sm70fp::ffma(47, 45, 51, 46), Fixed); // r' = v + p - q p
            p!(sm70fp::ffma(32, 47, 53, 32), Fixed); // k accumulator
            p!(sm70fp::fadd(48, 47, 30), Fixed);
            p!(sm70ops::iadd3_imm(48, 48, 0u32.wrapping_sub(MAGIC)), Fixed); // the integer r'
            c.push((w(imad_wide_u32_imm(56, 48, k.e[t] as u32, 0))?, Fixed));
            p!(sm70fp::imad_imm(57, 48, (k.e[t] >> 32) as u32, 57), Fixed);
            c.push((w(iadd3_carry(34, 34, 56, 0))?, Fixed));
            c.push((w(imad_x_carry(35, 35, 57, 0))?, Fixed));
            if dbg.is_some() {
                for (s, r) in [(0u32, 43u8), (1, 44), (2, 48), (3, 34), (4, 35)] {
                    p!(sm70::store_global_32(62, r, (4 * (5 * t as u32 + s)) as i32), Store);
                }
            }
        }
        // k = round(the accumulator), then X + k (2^64 - P).
        p!(sm70fp::fadd(58, 32, 30), Fixed);
        p!(sm70ops::iadd3_imm(58, 58, 0u32.wrapping_sub(MAGIC)), Fixed);
        c.push((w(imad_wide_u32_imm(56, 58, k.np as u32, 0))?, Fixed));
        p!(sm70fp::imad_imm(57, 58, (k.np >> 32) as u32, 57), Fixed);
        c.push((w(iadd3_carry(34, 34, 56, 0))?, Fixed));
        c.push((w(imad_x_carry(35, 35, 57, 0))?, Fixed));
        let fr = if wpt == 4 { 96 + j as u8 } else { 60 };
        c.push((w(i2f_s64(fr, 34, 0))?, Fixed));
        p!(sm70::mov_imm(61, TWO_M46), Fixed);
        p!(sm70fp::fmul(fr, fr, 61), Fixed);
        if wpt == 1 {
            p!(sm70::store_global_32(28, 60, 0), Store);
        }
    }
    if wpt == 4 {
        p!(sm70::store_global_128(28, 96, 0), Store);
    }
    if dbg.is_some() {
        for (s, r) in [(40u32, 32u8), (41, 58), (42, 34), (43, 35), (44, 60)] {
            p!(sm70::store_global_32(62, r, (4 * s) as i32), Store);
        }
    }
    c.push((sm70::exit(), sm70sched::Kind::Exit));
    let words = finish(c, o);
    Ok(Gemm1 { words, registers: 100 + sm70::RESERVED_GPRS, grid: [n * n / wpt / 256, 1, 1], block: [256, 1, 1] })
}

/// The constants table of gemm2's reduced epilogue (exacttc::Opt2::reduce16): for each modulus,
/// 8 words: 1/p, -p, p (f32 bits), p << 20, 16384 mod p, 0, 0, 0.
pub fn reduce_table() -> Vec<u32> {
    let mut v = Vec::new();
    for &m in &MODULI {
        v.extend_from_slice(&[(1.0f32 / m as f32).to_bits(), (-(m as f32)).to_bits(), (m as f32).to_bits(), m << 20, 16384 % m, 0, 0, 0]);
    }
    v
}

/// T6 fix 5: the rebuild from the reduced 16-bit planes (r' in [p/2 - 1, 3p/2 + 1], two a word,
/// row-major), 8 words a thread: one LDG.128 a plane, two STG.128. No remainder step is left.
pub fn rebuild16(planes: [u64; 8], out: u64, n: u32) -> Result<Gemm1, String> {
    use sm70sched::Kind::{Fixed, Load, Store};
    let k = crt();
    window("out", out, 4 * n as u64 * n as u64)?;
    for (t, &p) in planes.iter().enumerate() {
        window(&format!("16-bit plane {t}"), p, 2 * n as u64 * n as u64)?;
    }
    let mut c: Vec<(Inst, sm70sched::Kind)> = Vec::new();
    macro_rules! p {
        ($x:expr, $k:expr) => {
            c.push(($x.map_err(|e| fe(&e))?, $k))
        };
    }
    let w = |r: Result<Inst, crate::exacttc::Error>| r.map_err(|e| format!("{e}"));
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X), Fixed);
    p!(sm70ops::s2r(1, sm70ops::SV_CTAID_X), Fixed);
    p!(sm70fp::imad_imm(2, 1, 256, 0), Fixed);
    p!(sm70ops::shl_imm(3, 2, 4), Fixed); // 16 bytes a thread in each plane
    for (t, &pl) in planes.iter().enumerate() {
        let r = 12 + 2 * t as u8;
        p!(sm70::mov_imm(r, pl as u32), Fixed);
        p!(sm70ops::iadd3(r, r, 3), Fixed);
        p!(sm70::mov_imm(r + 1, (pl >> 32) as u32), Fixed);
    }
    p!(sm70ops::shl_imm(4, 2, 5), Fixed); // 32 bytes of out a thread
    p!(sm70::mov_imm(28, out as u32), Fixed);
    p!(sm70ops::iadd3(28, 28, 4), Fixed);
    p!(sm70::mov_imm(29, (out >> 32) as u32), Fixed);
    p!(sm70::mov_imm(30, MAGIC), Fixed);
    for t in 0..8u8 {
        p!(sm70bits::load_global(64 + 4 * t, 12 + 2 * t, 0, 4), Load);
    }
    for j in 0..8u32 {
        p!(sm70::mov_imm(32, 0), Fixed);
        p!(sm70::mov_imm(34, 0), Fixed);
        p!(sm70::mov_imm(35, 0), Fixed);
        for t in 0..8usize {
            let src = 64 + 4 * t as u8 + (j / 2) as u8;
            if j % 2 == 0 {
                p!(sm70bits::lop_imm(48, src, 0xFFFF, sm70bits::Logic::And), Fixed);
            } else {
                p!(sm70bits::shr_imm(48, src, 16, false), Fixed);
            }
            c.push((w(i2fp_f32_s32(47, 48, 0))?, Fixed));
            p!(sm70::mov_imm(53, k.f[t].to_bits()), Fixed);
            p!(sm70fp::ffma(32, 47, 53, 32), Fixed);
            c.push((w(imad_wide_u32_imm(56, 48, k.e[t] as u32, 0))?, Fixed));
            p!(sm70fp::imad_imm(57, 48, (k.e[t] >> 32) as u32, 57), Fixed);
            c.push((w(iadd3_carry(34, 34, 56, 0))?, Fixed));
            c.push((w(imad_x_carry(35, 35, 57, 0))?, Fixed));
        }
        p!(sm70fp::fadd(58, 32, 30), Fixed);
        p!(sm70ops::iadd3_imm(58, 58, 0u32.wrapping_sub(MAGIC)), Fixed);
        c.push((w(imad_wide_u32_imm(56, 58, k.np as u32, 0))?, Fixed));
        p!(sm70fp::imad_imm(57, 58, (k.np >> 32) as u32, 57), Fixed);
        c.push((w(iadd3_carry(34, 34, 56, 0))?, Fixed));
        c.push((w(imad_x_carry(35, 35, 57, 0))?, Fixed));
        let fr = 96 + j as u8;
        c.push((w(i2f_s64(fr, 34, 0))?, Fixed));
        p!(sm70::mov_imm(61, TWO_M46), Fixed);
        p!(sm70fp::fmul(fr, fr, 61), Fixed);
    }
    p!(sm70::store_global_128(28, 96, 0), Store);
    p!(sm70::store_global_128(28, 100, 16), Store);
    c.push((sm70::exit(), sm70sched::Kind::Exit));
    let words = finish(c, Opt6 { timed: true, ..Default::default() });
    Ok(Gemm1 { words, registers: 104 + sm70::RESERVED_GPRS, grid: [n * n / 8 / 256, 1, 1], block: [256, 1, 1] })
}

/// Fix B1: the rebuild from byte planes (exacttc::Opt2::bytes: r = c - RN(c/p) p as an int8, a
/// row's 16-byte group holding at byte 4t + k the column 2t + (k & 1) + 8 (k >> 1)). 16 words a
/// thread: one LDG.128 a plane, 4 STG.128. A byte is sign-extended by PRMT with the sign-replicate
/// selector nibbles (PTX ISA prmt: a nibble's msb replicates the picked byte's sign), then
/// r' = r + p in [p/2 - 1, 3p/2 + 1], as rebuild16's input.
pub fn rebuild8(planes: [u64; 8], out: u64, n: u32) -> Result<Gemm1, String> {
    use sm70sched::Kind::{Fixed, Load, Store};
    let k = crt();
    window("out", out, 4 * n as u64 * n as u64)?;
    for (t, &p) in planes.iter().enumerate() {
        window(&format!("byte plane {t}"), p, n as u64 * n as u64)?;
    }
    let mut c: Vec<(Inst, sm70sched::Kind)> = Vec::new();
    macro_rules! p {
        ($x:expr, $k:expr) => {
            c.push(($x.map_err(|e| fe(&e))?, $k))
        };
    }
    let w = |r: Result<Inst, crate::exacttc::Error>| r.map_err(|e| format!("{e}"));
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X), Fixed);
    p!(sm70ops::s2r(1, sm70ops::SV_CTAID_X), Fixed);
    p!(sm70fp::imad_imm(2, 1, 256, 0), Fixed);
    p!(sm70ops::shl_imm(3, 2, 4), Fixed); // 16 bytes a thread in each plane
    for (t, &pl) in planes.iter().enumerate() {
        let r = 12 + 2 * t as u8;
        p!(sm70::mov_imm(r, pl as u32), Fixed);
        p!(sm70ops::iadd3(r, r, 3), Fixed);
        p!(sm70::mov_imm(r + 1, (pl >> 32) as u32), Fixed);
    }
    p!(sm70ops::shl_imm(4, 2, 6), Fixed); // 64 bytes of out a thread
    p!(sm70::mov_imm(28, out as u32), Fixed);
    p!(sm70ops::iadd3(28, 28, 4), Fixed);
    p!(sm70::mov_imm(29, (out >> 32) as u32), Fixed);
    p!(sm70::mov_imm(30, MAGIC), Fixed);
    for t in 0..8u8 {
        p!(sm70bits::load_global(64 + 4 * t, 12 + 2 * t, 0, 4), Load);
    }
    for col in 0..16u32 {
        let b = 4 * ((col & 7) >> 1) + (col & 1) + 2 * (col >> 3);
        let bs = b & 3;
        let sel = bs | (8 | bs) << 4 | (8 | bs) << 8 | (8 | bs) << 12;
        p!(sm70::mov_imm(32, 0), Fixed);
        p!(sm70::mov_imm(34, 0), Fixed);
        p!(sm70::mov_imm(35, 0), Fixed);
        for (t, &m) in MODULI.iter().enumerate() {
            let src = 64 + 4 * t as u8 + (b >> 2) as u8;
            c.push((w(crate::exacttc::prmt_imm(48, src, sel, src, 0))?, Fixed));
            p!(sm70ops::iadd3_imm(48, 48, m), Fixed); // r' = r + p
            c.push((w(i2fp_f32_s32(47, 48, 0))?, Fixed));
            p!(sm70::mov_imm(53, k.f[t].to_bits()), Fixed);
            p!(sm70fp::ffma(32, 47, 53, 32), Fixed);
            c.push((w(imad_wide_u32_imm(56, 48, k.e[t] as u32, 0))?, Fixed));
            p!(sm70fp::imad_imm(57, 48, (k.e[t] >> 32) as u32, 57), Fixed);
            c.push((w(iadd3_carry(34, 34, 56, 0))?, Fixed));
            c.push((w(imad_x_carry(35, 35, 57, 0))?, Fixed));
        }
        p!(sm70fp::fadd(58, 32, 30), Fixed);
        p!(sm70ops::iadd3_imm(58, 58, 0u32.wrapping_sub(MAGIC)), Fixed);
        c.push((w(imad_wide_u32_imm(56, 58, k.np as u32, 0))?, Fixed));
        p!(sm70fp::imad_imm(57, 58, (k.np >> 32) as u32, 57), Fixed);
        c.push((w(iadd3_carry(34, 34, 56, 0))?, Fixed));
        c.push((w(imad_x_carry(35, 35, 57, 0))?, Fixed));
        let fr = 96 + col as u8;
        c.push((w(i2f_s64(fr, 34, 0))?, Fixed));
        p!(sm70::mov_imm(61, TWO_M46), Fixed);
        p!(sm70fp::fmul(fr, fr, 61), Fixed);
    }
    for q in 0..4u8 {
        p!(sm70::store_global_128(28, 96 + 4 * q, 16 * q as i32), Store);
    }
    c.push((sm70::exit(), sm70sched::Kind::Exit));
    let words = finish(c, Opt6 { timed: true, ..Default::default() });
    Ok(Gemm1 { words, registers: 112 + sm70::RESERVED_GPRS, grid: [n * n / 16 / 256, 1, 1], block: [256, 1, 1] })
}

/// Structural S2: B's remainders through shared memory, so a warp writes a Bt row in one 128-byte
/// piece. A block takes columns cb .. cb + 31 and k kb .. kb + 127 (32 words of 4 k).
/// - Thread (ty = tid >> 5, tx = tid & 31) reads B[kb + 4q + i][cb + tx] for q = 4 ty + r
///   (r, i < 4): a warp's loads are a row's 32 consecutive words.
/// - For each modulus it packs the 4 bytes of (q, tx) and stores the word at sh[t][q][tx]
///   (rows padded to 33 words: column reads fall in 32 different banks).
/// - BAR.SYNC; then for c = 4 ty + r it loads sh[t][tx][c] and stores it at
///   Bt_t[cb + c][kb + 4 tx]: a warp's 32 stores are 128 consecutive bytes.
/// STS / LDS in ptxas's form (exacttc::sts32 / lds32), timed by sm70timed.
pub fn residues_bt(src: u64, planes: [u64; 8], n: u32, timed: bool) -> Result<Gemm1, String> {
    residues_bt_fence(src, planes, n, timed, 0)
}

/// residues_bt with a debug fence: 1 = every instruction after the barrier waits on all
/// scoreboards with delay 15; 2 = every instruction before it. (Finding the timed version's fault.)
pub fn residues_bt_fence(src: u64, planes: [u64; 8], n: u32, timed: bool, fence: u8) -> Result<Gemm1, String> {
    residues_bt_range(src, planes, n, timed, fence, (0, 0))
}

/// `range` (instruction indices, end not included): those instructions wait on all scoreboards, delay 15.
pub fn residues_bt_range(src: u64, planes: [u64; 8], n: u32, timed: bool, fence: u8, range: (usize, usize)) -> Result<Gemm1, String> {
    use sm70sched::Kind::{Fixed, Load, Store};
    if !n.is_power_of_two() || n < 1024 {
        return Err(format!("n {n}: a power of 2, at least 1024"));
    }
    window("source", src, 4 * n as u64 * n as u64)?;
    for (t, &p) in planes.iter().enumerate() {
        window(&format!("plane {t}"), p, n as u64 * n as u64)?;
    }
    let mut c: Vec<(Inst, sm70sched::Kind)> = Vec::new();
    macro_rules! p {
        ($x:expr, $k:expr) => {
            c.push(($x.map_err(|e| fe(&e))?, $k))
        };
    }
    let w = |r: Result<Inst, crate::exacttc::Error>| r.map_err(|e| format!("{e}"));
    let lgc = (n / 32).trailing_zeros() as u8; // column blocks
    let vr = |i: u32| (64 + i) as u8;
    let br = |i: u32| (84 + i) as u8;
    p!(sm70ops::s2r(0, sm70ops::SV_TID_X), Fixed);
    p!(sm70ops::s2r(1, sm70ops::SV_CTAID_X), Fixed);
    p!(sm70bits::lop_imm(2, 0, 31, sm70bits::Logic::And), Fixed); // tx
    p!(sm70bits::shr_imm(3, 0, 5, false), Fixed); // ty
    p!(sm70bits::lop_imm(5, 1, n / 32 - 1, sm70bits::Logic::And), Fixed); // column block
    p!(sm70bits::shr_imm(6, 1, lgc, false), Fixed); // k block
    p!(sm70ops::shl_imm(5, 5, 5), Fixed); // cb
    p!(sm70ops::shl_imm(6, 6, 7), Fixed); // kb
    // load address: B + ((kb + 16 ty) n + cb + tx) 4
    p!(sm70ops::shl_imm(7, 3, 4), Fixed);
    p!(sm70ops::iadd3(7, 7, 6), Fixed);
    p!(sm70ops::iadd3(8, 5, 2), Fixed);
    p!(sm70::mov_imm(10, src as u32), Fixed);
    p!(sm70fp::imad_imm(10, 7, 4 * n, 10), Fixed);
    p!(sm70fp::imad_imm(10, 8, 4, 10), Fixed);
    p!(sm70::mov_imm(11, (src >> 32) as u32), Fixed);
    for r in 0..4u32 {
        for i in 0..4u32 {
            p!(sm70ops::load_global_32(vr(4 * r + i), 10, ((4 * r + i) * 4 * n) as i32), Load);
        }
    }
    // shared addresses: STS at ((4 ty) 33 + tx) 4, LDS at (tx 33 + 4 ty) 4
    p!(sm70::mov_imm(41, 0), Fixed);
    p!(sm70fp::imad_imm(40, 3, 4 * 33 * 4, 41), Fixed);
    p!(sm70fp::imad_imm(40, 2, 4, 40), Fixed);
    p!(sm70fp::imad_imm(42, 2, 33 * 4, 41), Fixed);
    p!(sm70fp::imad_imm(42, 3, 16, 42), Fixed);
    // the plane pointers: plane + (cb + 4 ty) n + kb + 4 tx
    p!(sm70ops::shl_imm(43, 3, 2), Fixed);
    p!(sm70ops::iadd3(43, 43, 5), Fixed);
    p!(sm70ops::shl_imm(44, 2, 2), Fixed);
    p!(sm70ops::iadd3(44, 44, 6), Fixed);
    p!(sm70fp::imad_imm(44, 43, n, 44), Fixed);
    for (t, &pl) in planes.iter().enumerate() {
        let r = 12 + 2 * t as u8;
        p!(sm70::mov_imm(r, pl as u32), Fixed);
        p!(sm70ops::iadd3(r, r, 44), Fixed);
        p!(sm70::mov_imm(r + 1, (pl >> 32) as u32), Fixed);
    }
    p!(sm70::mov_imm(30, TWO23), Fixed);
    p!(sm70::mov_imm(31, MAGIC), Fixed);
    p!(sm70::mov_imm(32, NEG_MAGIC), Fixed);
    for i in 0..16u32 {
        p!(sm70fp::fmul(vr(i), vr(i), 30), Fixed);
    }
    for (t, &m) in MODULI.iter().enumerate() {
        p!(sm70::mov_imm(33, (1.0f32 / m as f32).to_bits()), Fixed);
        p!(sm70::mov_imm(34, (-(m as f32)).to_bits()), Fixed);
        for i in 0..16u32 {
            p!(sm70fp::ffma(45, vr(i), 33, 31), Fixed);
            p!(sm70fp::fadd(45, 45, 32), Fixed);
            p!(sm70fp::ffma(46, 45, 34, vr(i)), Fixed);
            p!(sm70fp::fadd(br(i), 46, 31), Fixed);
        }
        for r in 0..4u32 {
            // the word of q = 4 ty + r: bytes of values 4r .. 4r + 3
            c.push((w(crate::exacttc::prmt_imm(56, br(4 * r), 0x40, br(4 * r + 1), 0))?, Fixed));
            c.push((w(crate::exacttc::prmt_imm(57, br(4 * r + 2), 0x40, br(4 * r + 3), 0))?, Fixed));
            // each modulus its own registers (R100 + 4 t + r): no register is written again
            // while a store may still read it
            let pk = 100 + 4 * t as u8 + r as u8;
            c.push((w(crate::exacttc::prmt_imm(pk, 56, 0x5410, 57, 0))?, Fixed));
            c.push((w(crate::exacttc::sts32(40, pk, (t as u32 * 32 * 33 + r * 33) * 4, 0))?, Store));
        }
    }
    p!(crate::sm80async::bar_sync(0, 0), sm70sched::Kind::Nop);
    for t in 0..8u32 {
        for r in 0..4u32 {
            c.push((w(crate::exacttc::lds32(132 + 4 * t as u8 + r as u8, 42, (t * 32 * 33 + r) * 4, 0))?, Load));
        }
        for r in 0..4u32 {
            p!(sm70::store_global_32(12 + 2 * t as u8, 132 + 4 * t as u8 + r as u8, (r * n) as i32), Store);
        }
    }
    c.push((sm70::exit(), sm70sched::Kind::Exit));
    let mut words = finish(c, Opt6 { timed, ..Default::default() });
    // The barrier waits on every scoreboard: no shared store's register read is left in flight
    // when the block passes it (sm70timed gives STS a read scoreboard; ptxas gives it none).
    let bar = (0..words.len()).step_by(4).find(|&q| words[q] & 0xFFF == crate::sm70sync::BAR_OPCODE).unwrap_or(0);
    for q in (0..words.len()).step_by(4) {
        if q == bar {
            words[q + 3] |= 0x3F << 20;
        }
        if (fence == 1 && q > bar) || (fence == 2 && q < bar) || (q / 4 >= range.0 && q / 4 < range.1) {
            words[q + 3] = (words[q + 3] & !(0xF << 9)) | 15 << 9 | 0x3F << 20;
        }
    }
    let _ = bar;
    Ok(Gemm1 { words, registers: 164 + sm70::RESERVED_GPRS, grid: [(n / 32) * (n / 128), 1, 1], block: [256, 1, 1] })
}

pub const RESIDUES_BT_SHARED: u32 = 8 * 32 * 33 * 4;
