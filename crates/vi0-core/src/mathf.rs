//! Floating-point math without std: bit tricks, range reduction, polynomials.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const INV_LN2: f64 = 1.44269504088896338700e+00;
const PIO2_HI: f64 = 1.57079632673412561417e+00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const TWO_OVER_PI: f64 = 6.36619772367581382433e-01;
const SQRT2: f64 = 1.41421356237309514547e+00;

pub fn abs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !(1u64 << 63))
}

pub fn floor(x: f64) -> f64 {
    if x != x || abs(x) >= 4503599627370496.0 {
        return x;
    }
    let t = (x as i64) as f64;
    if t > x {
        t - 1.0
    } else {
        t
    }
}

fn round(x: f64) -> f64 {
    floor(x + 0.5)
}

/// 2^k for k in -1022..=1023.
fn pow2(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

fn scale(x: f64, k: i64) -> f64 {
    let k1 = k / 2;
    x * pow2(k1) * pow2(k - k1)
}

pub fn sqrt(x: f64) -> f64 {
    if x != x || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x == f64::INFINITY {
        return x;
    }
    let (v, post) = if x < 1e-300 { (x * pow2(54), pow2(-27)) } else { (x, 1.0) };
    let mut y = f64::from_bits((v.to_bits() >> 1) + (1023u64 << 51));
    for _ in 0..6 {
        y = 0.5 * (y + v / y);
    }
    y * post
}

pub fn sqrtf(x: f32) -> f32 {
    sqrt(x as f64) as f32
}

pub fn exp(x: f64) -> f64 {
    if x != x {
        return x;
    }
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -745.2 {
        return 0.0;
    }
    let k = round(x * INV_LN2);
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0;
    let mut n = 14.0;
    while n >= 1.0 {
        p = 1.0 + p * r / n;
        n -= 1.0;
    }
    scale(p, k as i64)
}

pub fn expf(x: f32) -> f32 {
    exp(x as f64) as f32
}

pub fn ln(x: f64) -> f64 {
    if x != x || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return x;
    }
    let (v, mut e) = if x < 1e-300 { (x * pow2(54), -54i64) } else { (x, 0i64) };
    let bits = v.to_bits();
    e += ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = 0.0;
    let mut k = 23.0;
    while k >= 3.0 {
        p = (p + 1.0 / k) * s2;
        k -= 2.0;
    }
    let lnm = 2.0 * s + 2.0 * s * p;
    let ef = e as f64;
    ef * LN2_HI + (lnm + ef * LN2_LO)
}

fn powi(x: f64, n: i64) -> f64 {
    let mut b = x;
    let mut e = if n < 0 { -n } else { n };
    let mut r = 1.0;
    while e > 0 {
        if e & 1 == 1 {
            r *= b;
        }
        b *= b;
        e >>= 1;
    }
    if n < 0 {
        1.0 / r
    } else {
        r
    }
}

pub fn powf(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x != x || y != y {
        return f64::NAN;
    }
    let int_y = floor(y) == y;
    if int_y && abs(y) <= 1024.0 {
        return powi(x, y as i64);
    }
    if x == 0.0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if x < 0.0 {
        if !int_y {
            return f64::NAN;
        }
        let r = exp(y * ln(-x));
        let odd = abs(y) < 9007199254740992.0 && floor(y * 0.5) != y * 0.5;
        return if odd { -r } else { r };
    }
    exp(y * ln(x))
}

pub fn tanh(x: f64) -> f64 {
    if x != x {
        return x;
    }
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }
    1.0 - 2.0 / (exp(2.0 * x) + 1.0)
}

pub fn sin_cos(x: f64) -> (f64, f64) {
    if x != x || abs(x) == f64::INFINITY {
        return (f64::NAN, f64::NAN);
    }
    let n = round(x * TWO_OVER_PI);
    let r = (x - n * PIO2_HI) - n * PIO2_LO;
    let r2 = r * r;
    // sin r = r(1 - r2/(2*3)(1 - r2/(4*5)(...)))
    let mut s = 1.0;
    let mut c = 1.0;
    let mut k = 20.0;
    while k >= 2.0 {
        s = 1.0 - s * r2 / (k * (k + 1.0));
        c = 1.0 - c * r2 / ((k - 1.0) * k);
        k -= 2.0;
    }
    let s = s * r;
    match ((n as i64) % 4 + 4) % 4 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

pub fn sin(x: f64) -> f64 {
    sin_cos(x).0
}

pub fn cos(x: f64) -> f64 {
    sin_cos(x).1
}
