//! CPU reference for every engine op, written block by block from the GGUF
//! formats (not translated from the kernels), so the two can check each other.
use crate::gguf::DType;

fn f16(b: &[u8], at: usize) -> f32 {
    let h = u16::from_le_bytes([b[at], b[at + 1]]);
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 1 { -v } else { v }
}

/// 6-bit (scale, min) pairs of the 8 sub-blocks of a Q4_K/Q5_K super-block.
fn k4_scales(s: &[u8]) -> [(f32, f32); 8] {
    let mut out = [(0.0, 0.0); 8];
    for (j, o) in out.iter_mut().enumerate() {
        *o = if j < 4 {
            ((s[j] & 63) as f32, (s[j + 4] & 63) as f32)
        } else {
            (((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4)) as f32, ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) as f32)
        };
    }
    out
}

/// Dequantises one row of `cols` values.
pub fn dequant_row(t: DType, row: &[u8], cols: usize, out: &mut [f32]) {
    match t {
        DType::F32 => (0..cols).for_each(|i| out[i] = f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap())),
        DType::F16 => (0..cols).for_each(|i| out[i] = f16(row, i * 2)),
        DType::Q8_0 => {
            for b in 0..cols / 32 {
                let blk = &row[b * 34..];
                let d = f16(blk, 0);
                for i in 0..32 {
                    out[b * 32 + i] = d * blk[2 + i] as i8 as f32;
                }
            }
        }
        DType::Q4K | DType::Q5K => {
            let (size, has_high) = if t == DType::Q4K { (144, false) } else { (176, true) };
            for sb in 0..cols / 256 {
                let blk = &row[sb * size..];
                let (d, dmin) = (f16(blk, 0), f16(blk, 2));
                let sc = k4_scales(&blk[4..16]);
                let (qh, qs) = if has_high { (&blk[16..48], &blk[48..176]) } else { (&blk[0..0], &blk[16..144]) };
                let y = &mut out[sb * 256..];
                // Four chunks of 64: low nibbles give the first 32 values, high nibbles the next 32.
                for chunk in 0..4 {
                    for half in 0..2 {
                        let (scale, min) = sc[chunk * 2 + half];
                        for l in 0..32 {
                            let byte = qs[chunk * 32 + l];
                            let mut q = if half == 0 { byte & 0xF } else { byte >> 4 } as i32;
                            if has_high && (qh[l] >> (chunk * 2 + half)) & 1 == 1 {
                                q += 16;
                            }
                            y[chunk * 64 + half * 32 + l] = d * scale * q as f32 - dmin * min;
                        }
                    }
                }
            }
        }
        DType::Q6K => {
            for sb in 0..cols / 256 {
                let blk = &row[sb * 210..];
                let (ql, qh, scales, d) = (&blk[0..128], &blk[128..192], &blk[192..208], f16(blk, 208));
                let y = &mut out[sb * 256..];
                for half in 0..2 {
                    for l in 0..32 {
                        let (lo0, lo1, h) = (ql[half * 64 + l], ql[half * 64 + l + 32], qh[half * 32 + l]);
                        let q = [
                            (lo0 & 0xF) | ((h & 3) << 4),
                            (lo1 & 0xF) | (((h >> 2) & 3) << 4),
                            (lo0 >> 4) | (((h >> 4) & 3) << 4),
                            (lo1 >> 4) | (((h >> 6) & 3) << 4),
                        ];
                        for (k, &qv) in q.iter().enumerate() {
                            let s = scales[half * 8 + l / 16 + 2 * k] as i8 as f32;
                            y[half * 128 + k * 32 + l] = d * s * (qv as i32 - 32) as f32;
                        }
                    }
                }
            }
        }
        DType::Other(_) => out[..cols].fill(f32::NAN),
    }
}

/// y = W x for a row-major quantised matrix, rows split over threads.
pub fn matvec(t: DType, w: &[u8], rows: usize, cols: usize, row_bytes: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; rows];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (c, part) in y.chunks_mut(per).enumerate() {
            s.spawn(move || {
                let mut row = vec![0f32; cols];
                for (i, out) in part.iter_mut().enumerate() {
                    let r = c * per + i;
                    dequant_row(t, &w[r * row_bytes..(r + 1) * row_bytes], cols, &mut row);
                    *out = row.iter().zip(x).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32;
                }
            });
        }
    });
    y
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(v, w)| (*v as f64 * inv) as f32 * w).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn rope(v: &mut [f32], heads: usize, head_dim: usize, rot_dim: usize, pos: usize, theta: f32, factors: Option<&[f32]>, neox: bool) {
    let half = rot_dim / 2;
    for h in 0..heads {
        let p = &mut v[h * head_dim..];
        for i in 0..half {
            let mut freq = (theta as f64).powf(-2.0 * i as f64 / rot_dim as f64);
            if let Some(f) = factors {
                freq /= f[i] as f64;
            }
            let (s, c) = (pos as f64 * freq).sin_cos();
            let (i0, i1) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
            let (a, b) = (p[i0] as f64, p[i1] as f64);
            p[i0] = (a * c - b * s) as f32;
            p[i1] = (a * s + b * c) as f32;
        }
    }
}

/// Softmax attention of every query head over `len` cached positions.
pub fn attention(q: &[f32], kc: &[f32], vc: &[f32], heads: usize, kv_heads: usize, head_dim: usize, len: usize) -> Vec<f32> {
    let kv_dim = kv_heads * head_dim;
    let mut out = vec![0f32; heads * head_dim];
    for h in 0..heads {
        let kvh = h / (heads / kv_heads);
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let scores: Vec<f64> = (0..len)
            .map(|t| {
                let k = &kc[t * kv_dim + kvh * head_dim..];
                qh.iter().zip(k).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (head_dim as f64).sqrt()
            })
            .collect();
        let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f64 = e.iter().sum();
        for i in 0..head_dim {
            out[h * head_dim + i] = ((0..len).map(|t| e[t] * vc[t * kv_dim + kvh * head_dim + i] as f64).sum::<f64>() / sum) as f32;
        }
    }
    out
}

pub fn silu_mul(g: &[f32], u: &[f32]) -> Vec<f32> {
    g.iter().zip(u).map(|(g, u)| (*g as f64 / (1.0 + (-*g as f64).exp())) as f32 * u).collect()
}

pub fn argmax(x: &[f32]) -> u32 {
    x.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32
}
