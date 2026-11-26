//! `vi0os entropy <file.gguf>`: how many bytes a lossless coder could save on the
//! model's quantized weights, before any coder is built. For each type it splits a
//! block into its fields (scales, quants), takes the quants as the symbols they are
//! (4-bit for Q4_K, 5-bit for Q5_K, 6-bit for Q6_K, 8-bit for Q8_0) and gives:
//! - the bits they take now;
//! - their order-0 entropy, one histogram per tensor (what a static per-tensor table
//!   coder could reach at best), and the average length of a Huffman code for it;
//! - the entropy given the previous symbol of the same row (whether context helps);
//! - the order-0 entropy of the scale bytes.
use crate::gguf::{DType, Gguf};
use std::path::Path;

/// Bits of an ideal code, given the counts.
fn entropy_bits(counts: &[u64]) -> f64 {
    let n: u64 = counts.iter().sum();
    counts.iter().filter(|&&c| c > 0).map(|&c| -(c as f64) * (c as f64 / n as f64).log2()).sum()
}

/// Bits of a Huffman code for these counts (whole-bit code lengths).
fn huffman_bits(counts: &[u64]) -> f64 {
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = Default::default();
    let mut depth = vec![0u32; counts.len()];
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (s, &c) in counts.iter().enumerate().filter(|(_, &c)| c > 0) {
        members.push(vec![s]);
        heap.push(std::cmp::Reverse((c, members.len() - 1)));
    }
    if members.len() < 2 {
        return counts.iter().sum::<u64>() as f64;
    }
    while heap.len() > 1 {
        let std::cmp::Reverse((a, i)) = heap.pop().unwrap();
        let std::cmp::Reverse((b, j)) = heap.pop().unwrap();
        let mut both = std::mem::take(&mut members[i]);
        both.extend(std::mem::take(&mut members[j]));
        for &s in &both {
            depth[s] += 1;
        }
        members.push(both);
        heap.push(std::cmp::Reverse((a + b, members.len() - 1)));
    }
    counts.iter().zip(&depth).map(|(&c, &d)| c as f64 * d as f64).sum()
}

#[derive(Default)]
struct Tally {
    tensors: usize,
    bytes: u64,
    quant_bits_now: f64,
    quant_h0: f64,
    quant_huff: f64,
    quant_h1: f64,
    scale_bytes: u64,
    scale_h0: f64,
}

/// The quants of one block as symbols, in row order.
fn quants(dtype: DType, b: &[u8], out: &mut Vec<u8>) {
    match dtype {
        DType::Q4K => {
            for j in 0..4 {
                let qs = &b[16 + 32 * j..48 + 32 * j];
                out.extend(qs.iter().map(|q| q & 0xF));
                out.extend(qs.iter().map(|q| q >> 4));
            }
        }
        DType::Q5K => {
            let (qh, qs) = (&b[16..48], &b[48..176]);
            for j in 0..4 {
                for hi in 0..2 {
                    for l in 0..32 {
                        let q = qs[32 * j + l];
                        let low = if hi == 1 { q >> 4 } else { q & 0xF };
                        out.push(low | (((qh[l] >> (2 * j + hi)) & 1) << 4));
                    }
                }
            }
        }
        DType::Q6K => {
            for n in 0..2 {
                let (ql, qh) = (&b[64 * n..64 * n + 64], &b[128 + 32 * n..160 + 32 * n]);
                for qd in 0..4 {
                    for l in 0..32 {
                        let q = ql[l + 32 * (qd & 1)];
                        let low = if qd >= 2 { q >> 4 } else { q & 0xF };
                        out.push(low | (((qh[l] >> (2 * qd)) & 3) << 4));
                    }
                }
            }
        }
        DType::Q8_0 => out.extend_from_slice(&b[2..34]),
        _ => {}
    }
}

/// (block bytes, quant bits, scale byte ranges) of a type.
fn layout(dtype: DType) -> Option<(usize, u32, &'static [(usize, usize)])> {
    Some(match dtype {
        DType::Q4K => (144, 4, &[(0, 16)]),
        DType::Q5K => (176, 5, &[(0, 16)]),
        DType::Q6K => (210, 6, &[(192, 210)]),
        DType::Q8_0 => (34, 8, &[(0, 2)]),
        _ => return None,
    })
}

/// Writes the largest layer tensor (blk.*, read for every token) of each quantized type to `dir` for outside coders:
/// `<type>.raw` (its bytes as stored), `<type>.sym` (its quants, a byte each, row by
/// row) and `<type>.txt` (columns, rows, block bytes).
pub fn dump(path: &Path, dir: &Path) -> Result<(), String> {
    let g = Gguf::open(path)?;
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    // SAFETY: read-only model file.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut largest: Vec<(DType, &str)> = Vec::new();
    for (name, t) in &g.tensors {
        if layout(t.dtype).is_none() || !name.starts_with("blk.") {
            continue;
        }
        match largest.iter_mut().find(|e| e.0 == t.dtype) {
            Some(e) if g.tensors[e.1].bytes < t.bytes => e.1 = name,
            Some(_) => {}
            None => largest.push((t.dtype, name)),
        }
    }
    for (dtype, name) in largest {
        let t = &g.tensors[name];
        let (block, _, _) = layout(dtype).unwrap();
        let bytes = &map[t.offset as usize..(t.offset + t.bytes) as usize];
        let mut sym = Vec::new();
        for b in bytes.chunks_exact(block) {
            quants(dtype, b, &mut sym);
        }
        let stem = dir.join(format!("{dtype:?}"));
        let w = |ext: &str, data: &[u8]| std::fs::write(stem.with_extension(ext), data).map_err(|e| e.to_string());
        w("raw", bytes)?;
        w("sym", &sym)?;
        w("txt", format!("{name} {} {} {block}
", t.dims[0], t.dims.get(1).copied().unwrap_or(1)).as_bytes())?;
        println!("{dtype:?}: {name}, {} bytes, {} symbols", bytes.len(), sym.len());
    }
    Ok(())
}

pub fn run(path: &Path) -> Result<(), String> {
    let g = Gguf::open(path)?;
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    // SAFETY: read-only model file.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let mut by_type: Vec<(DType, Tally)> = Vec::new();
    let mut other = 0u64;
    for (name, t) in &g.tensors {
        let bytes = &map[t.offset as usize..(t.offset + t.bytes) as usize];
        let Some((block, qbits, scales)) = layout(t.dtype) else {
            other += t.bytes;
            continue;
        };
        let syms = 1usize << qbits;
        let (mut h0, mut h1, mut sc) = (vec![0u64; syms], vec![0u64; syms * syms], vec![0u64; 256]);
        let cols = t.dims[0] as usize;
        let blocks_per_row = cols / t.dtype.block().map_or(1, |b| b.0 as usize);
        let mut row = Vec::new();
        for (i, b) in bytes.chunks_exact(block).enumerate() {
            if i % blocks_per_row == 0 {
                row.clear();
            }
            let start = row.len();
            quants(t.dtype, b, &mut row);
            for k in start..row.len() {
                h0[row[k] as usize] += 1;
                if k > 0 {
                    h1[row[k - 1] as usize * syms + row[k] as usize] += 1;
                }
            }
            for &(a, z) in scales {
                for &v in &b[a..z] {
                    sc[v as usize] += 1;
                }
            }
        }
        let n: u64 = h0.iter().sum();
        let tally = match by_type.iter_mut().find(|e| e.0 == t.dtype) {
            Some(e) => &mut e.1,
            None => {
                by_type.push((t.dtype, Tally::default()));
                &mut by_type.last_mut().unwrap().1
            }
        };
        tally.tensors += 1;
        tally.bytes += t.bytes;
        tally.quant_bits_now += (n * qbits as u64) as f64;
        tally.quant_h0 += entropy_bits(&h0);
        tally.quant_huff += huffman_bits(&h0);
        // H(X | previous) = H(previous, X) - H(previous)
        tally.quant_h1 += entropy_bits(&h1) - entropy_bits(&h1.chunks(syms).map(|r| r.iter().sum()).collect::<Vec<u64>>());
        tally.scale_bytes += sc.iter().sum::<u64>();
        tally.scale_h0 += entropy_bits(&sc);
        let _ = name;
    }
    println!("{}: lossless headroom of the quantized weights", path.display());
    println!("| type | tensors | GB | quant bits now | order-0 entropy | Huffman | given previous | scale bytes: entropy/8 | best saving of the whole |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let (mut all, mut all_best) = (0f64, 0f64);
    for (dtype, t) in &by_type {
        let per = |bits: f64| bits / t.quant_bits_now * layout(*dtype).unwrap().1 as f64;
        let quant_bytes = t.quant_bits_now / 8.0;
        let rest = t.bytes as f64 - quant_bytes - t.scale_bytes as f64;
        let best = rest + t.scale_h0 / 8.0 + t.quant_h1.min(t.quant_h0) / 8.0;
        all += t.bytes as f64;
        all_best += best;
        println!(
            "| {dtype:?} | {} | {:.2} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.1}% |",
            t.tensors,
            t.bytes as f64 / 1e9,
            layout(*dtype).unwrap().1,
            per(t.quant_h0),
            per(t.quant_huff),
            per(t.quant_h1),
            t.scale_h0 / t.scale_bytes as f64 / 8.0,
            100.0 * (1.0 - best / t.bytes as f64)
        );
    }
    all += other as f64;
    all_best += other as f64;
    println!(
        "\nquantized + other tensors: {:.3} GB; an ideal order-0/1 coder: {:.3} GB, {:.1}% fewer bytes",
        all / 1e9,
        all_best / 1e9,
        100.0 * (1.0 - all_best / all)
    );
    Ok(())
}
