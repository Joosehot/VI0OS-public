//! T6's arithmetic, instruction by instruction on the CPU (f32 mul_add = FFMA, round to nearest
//! even), before the card: the remainders fit int8 and are right mod p, and the rebuild gives
//! back the exact sum, rounded once.
use vi0_arch::exact6::{crt, MODULI};

const MAGIC: f32 = 12582912.0; // 1.5 x 2^23

fn byte_of(r: f32) -> i8 {
    ((r + MAGIC).to_bits() & 0xFF) as u8 as i8
}

/// The residues kernel for one value s (an integer in [-2^24, 2^24]).
fn residue(s: f32, m: u32) -> i8 {
    let invp = 1.0f32 / m as f32;
    let q = s.mul_add(invp, MAGIC) - MAGIC;
    let r = q.mul_add(-(m as f32), s);
    assert!(r.fract() == 0.0);
    if m != 256 {
        assert!(r.abs() <= 127.0, "p {m}: s {s} gives r {r}");
    }
    byte_of(r)
}

/// The rebuild kernel for the 8 int32 sums c.
fn rebuild(c: [i32; 8]) -> f32 {
    let k = crt();
    let mut kacc = 0f32;
    let mut x: u64 = 0;
    for (t, &m) in MODULI.iter().enumerate() {
        let cp = (c[t] + ((m as i32) << 20)) as u32;
        let v = ((cp >> 14) * (16384 % m) + (cp & 0x3FFF)) as i32;
        assert!(v >= 0 && v < 1 << 23);
        let vf = v as f32;
        let q = vf.mul_add(1.0 / m as f32, MAGIC) - MAGIC;
        let rp = q.mul_add(-(m as f32), vf + m as f32);
        assert!(rp >= 0.0 && rp.fract() == 0.0 && rp < 400.0);
        kacc = rp.mul_add(k.f[t], kacc);
        let ri = ((rp + MAGIC).to_bits()).wrapping_sub(MAGIC.to_bits());
        assert_eq!(ri as f32, rp);
        x = x.wrapping_add((ri as u64).wrapping_mul(k.e[t]));
    }
    let kk = ((kacc + MAGIC).to_bits()).wrapping_sub(MAGIC.to_bits());
    let s = x.wrapping_add((kk as u64).wrapping_mul(k.np)) as i64;
    (s as f32) * 2f32.powi(-46) // `as f32` rounds to nearest even, as I2F.S64
}

fn rnd(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

#[test]
fn remainders_fit_and_are_right() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut vals: Vec<i64> = vec![0, 1, -1, 1 << 24, -(1 << 24), (1 << 24) - 1, 127, 128, -128, 229 * 1000 + 114, 253 * 66311 + 126];
    for _ in 0..2_000_000 {
        vals.push((rnd(&mut seed) % (1 << 25)) as i64 - (1 << 24));
    }
    for &x in &vals {
        for &m in &MODULI {
            let b = residue(x as f32, m) as i64;
            assert_eq!((x - b).rem_euclid(m as i64), 0, "x {x} p {m} byte {b}");
        }
    }
}

#[test]
fn the_rebuild_gives_the_exact_sum_rounded_once() {
    let mut seed = 0x0fed_cba9_8765_4321u64;
    let mut cases: Vec<i128> = vec![0, 1, -1, 1 << 61, -(1 << 61), (1 << 61) - 1, 12345, -987654321];
    for _ in 0..1_000_000 {
        let v = (rnd(&mut seed) >> 2) as i64 as i128 % (1i128 << 61);
        cases.push(if rnd(&mut seed) & 1 == 1 { v } else { -v });
    }
    for &s in &cases {
        // Any int32 sums that are s mod p and in range: s mod p plus a random multiple of p.
        let mut c = [0i32; 8];
        for (t, &m) in MODULI.iter().enumerate() {
            let r = s.rem_euclid(m as i128) as i64;
            // in range: |c| <= 2^27 (8192 x 128^2)
            let j = (rnd(&mut seed) % 1_000_000) as i64 - 500_000;
            c[t] = (r + j * m as i64) as i32;
        }
        // s rounded once to f32 (Rust's i128 to f32 is round to nearest even), times 2^-46.
        let exact = (s as f32) * 2f32.powi(-46);
        assert_eq!(rebuild(c).to_bits(), exact.to_bits(), "s {s}");
    }
}
