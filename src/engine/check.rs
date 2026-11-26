//! `vi0os check <file.gguf>`: every GPU op against its CPU reference on the
//! model's own tensors, then a whole forward pass of a few tokens on both.
use super::reference as cpu;
use super::*;

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            })
            .collect()
    }
}

/// Largest difference relative to the reference's largest value.
fn rel(gpu: &[f32], reference: &[f32]) -> f64 {
    let scale = reference.iter().fold(1e-12f64, |m, v| m.max(v.abs() as f64));
    gpu.iter().zip(reference).fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs())) / scale
}

impl Model {
    fn up(&self, v: &[f32]) -> R<Buf> {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        Ok(Buf::new(&self.gpu.stream, self.gpu.stream.memcpy_stod(&bytes).map_err(err)?))
    }

    fn up_i32(&self, v: &[i32]) -> R<Buf> {
        let bytes: Vec<u8> = v.iter().flat_map(|i| i.to_le_bytes()).collect();
        Ok(Buf::new(&self.gpu.stream, self.gpu.stream.memcpy_stod(&bytes).map_err(err)?))
    }

    fn down(&self, ptr: u64, n: usize) -> R<Vec<f32>> {
        let mut out = vec![0f32; n];
        let s = &self.gpu.stream;
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut out, ptr, s.cu_stream()).map_err(err)? };
        s.synchronize().map_err(err)?;
        Ok(out)
    }
}

pub fn run(path: &Path) -> R<bool> {
    let m = Model::load(path, 64, Gpu::open(0)?)?;
    let g = Gguf::open(path)?;
    let file = std::fs::File::open(path).map_err(err)?;
    // SAFETY: read-only model file.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(err)?;
    let bytes = |name: &str| -> R<(&Tensor, &[u8])> {
        let t = g.tensors.get(name).ok_or(format!("missing {name}"))?;
        Ok((t, &map[t.offset as usize..(t.offset + t.bytes) as usize]))
    };
    let floats = |name: &str| -> R<Vec<f32>> {
        let (_, b) = bytes(name)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };
    let hp = &m.hp;
    let mut rng = Rng(0x5EED_60);
    let mut ok = true;
    let mut report = |op: &str, err: f64| {
        let pass = err < 2e-3;
        ok &= pass;
        println!("  {op:<34} max rel diff {err:.2e}  {}", if pass { "ok" } else { "FAIL" });
    };
    println!("{} ({:?}): GPU kernels against the CPU reference", path.display(), hp.arch);

    let l0 = &m.layers[0];
    let mut mats: Vec<(String, &Mat)> = Vec::new();
    let names: &[&str] = if l0.qkv.len() == 1 { &["attn_qkv"] } else { &["attn_q", "attn_k", "attn_v"] };
    for (n, w) in names.iter().zip(&l0.qkv) {
        mats.push((format!("blk.0.{n}.weight"), w));
    }
    mats.push(("blk.0.attn_output.weight".into(), &l0.wo));
    let names: &[&str] = if l0.gate_up.len() == 1 { &["ffn_up"] } else { &["ffn_gate", "ffn_up"] };
    for (n, w) in names.iter().zip(&l0.gate_up) {
        mats.push((format!("blk.0.{n}.weight"), w));
    }
    mats.push(("blk.0.ffn_down.weight".into(), &l0.down));
    // A Q6_K ffn_down sits in other layers; find one, so every type in the file is covered.
    for l in 0..hp.layers {
        let name = format!("blk.{l}.ffn_down.weight");
        if g.tensors[&name].dtype != g.tensors["blk.0.ffn_down.weight"].dtype {
            mats.push((name, &m.layers[l].down));
            break;
        }
    }
    let out_name = if m.out.is_some() { "output.weight" } else { "token_embd.weight" };
    mats.push((out_name.into(), m.out.as_ref().unwrap_or(&m.embd)));
    for (name, w) in &mats {
        let (t, b) = bytes(name)?;
        let x = rng.vec(w.cols as usize);
        let xb = m.up(&x)?;
        let y = m.up(&vec![0f32; w.rows as usize])?;
        m.matmul(w, xb.ptr, w.cols as usize, y.ptr, w.rows as usize, 1, false)?;
        let gpu = m.down(y.ptr, w.rows as usize)?;
        let reference = cpu::matvec(t.dtype, b, w.rows as usize, w.cols as usize, w.row_bytes as usize, &x);
        report(&format!("matvec {name} {:?}", t.dtype), rel(&gpu, &reference));
    }
    // A batch of 11 rows spans two column tiles of the matmul kernel.
    {
        let (name, w) = &mats[0];
        let (t, b) = bytes(name)?;
        let (cols, rows, n) = (w.cols as usize, w.rows as usize, 11);
        let x = rng.vec(n * cols);
        let (xb, y) = (m.up(&x)?, m.up(&vec![0f32; n * rows])?);
        m.matmul(w, xb.ptr, cols, y.ptr, rows, n, false)?;
        let gpu = m.down(y.ptr, n * rows)?;
        let mut worst = 0f64;
        for c in 0..n {
            let reference = cpu::matvec(t.dtype, b, rows, cols, w.row_bytes as usize, &x[c * cols..(c + 1) * cols]);
            worst = worst.max(rel(&gpu[c * rows..(c + 1) * rows], &reference));
        }
        report(&format!("matmul {name}, {n} rows"), worst);
    }

    let (t, b) = bytes("token_embd.weight")?;
    let e = &m.embd;
    let token = 1234 % e.rows;
    let tb = m.up_i32(&[token as i32])?;
    launch!(m.gpu.stream, &m.gpu.getrow[&e.dtype], cfg((e.cols.div_ceil(256), 1), (256, 1), 0), (
        w = e.buf.ptr, o = m.x.ptr, t_ = tb.ptr, c = e.cols as i32, rb = e.row_bytes as i64,
    ))?;
    let gpu = m.down(m.x.ptr, e.cols as usize)?;
    let mut reference = vec![0f32; e.cols as usize];
    let rb = e.row_bytes as usize;
    cpu::dequant_row(t.dtype, &b[token as usize * rb..(token as usize + 1) * rb], e.cols as usize, &mut reference);
    report(&format!("getrow token_embd {:?}", t.dtype), rel(&gpu, &reference));

    let x = rng.vec(hp.embd);
    let w = floats("blk.0.attn_norm.weight")?;
    let xb = m.up(&x)?;
    m.rmsnorm(xb.ptr, l0.attn_norm.ptr, m.xn.ptr, 1)?;
    report("rmsnorm", rel(&m.down(m.xn.ptr, hp.embd)?, &cpu::rmsnorm(&x, &w, hp.eps)));

    let factors = ["rope_freqs.weight", "rope_factors_short.weight"].iter().find_map(|n| floats(n).ok());
    let v = rng.vec(hp.heads * hp.head_dim);
    let vb = m.up(&v)?;
    let pb = m.up_i32(&[37])?;
    m.rope(vb.ptr, hp.heads, v.len(), pb.ptr, 1)?;
    let mut reference = v.clone();
    cpu::rope(&mut reference, hp.heads, hp.head_dim, hp.rot_dim, 37, hp.theta, factors.as_deref(), hp.neox);
    report("rope (pos 37)", rel(&m.down(vb.ptr, v.len())?, &reference));

    // 20 positions on pages [3, 1] of a 4-page cache.
    let (len, table) = (20, [3i32, 1]);
    let kv_dim = hp.kv_heads * hp.head_dim;
    let (q, kc, vc) = (rng.vec(hp.heads * hp.head_dim), rng.vec(len * kv_dim), rng.vec(len * kv_dim));
    let (mut kpaged, mut vpaged) = (vec![0f32; 4 * PAGE * kv_dim], vec![0f32; 4 * PAGE * kv_dim]);
    for t in 0..len {
        let slot = table[t / PAGE] as usize * PAGE + t % PAGE;
        kpaged[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(&kc[t * kv_dim..(t + 1) * kv_dim]);
        vpaged[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(&vc[t * kv_dim..(t + 1) * kv_dim]);
    }
    let (qb, kb, vb) = (m.up(&q)?, m.up(&kpaged)?, m.up(&vpaged)?);
    let (pb, tb) = (m.up_i32(&[len as i32 - 1])?, m.up_i32(&table)?);
    launch!(m.gpu.stream, &m.gpu.attention, cfg((hp.heads as u32, 1), (128, 1), (len * 4) as u32), (
        q_ = qb.ptr, k_ = kb.ptr, v_ = vb.ptr, o = m.att.ptr, h = hp.heads as i32, kvh = hp.kv_heads as i32,
        hd = hp.head_dim as i32, p = pb.ptr, t_ = tb.ptr, mp = 2i32, ldq = q.len() as i32,
        sc = 1.0 / (hp.head_dim as f32).sqrt(),
    ))?;
    let reference = cpu::attention(&q, &kc, &vc, hp.heads, hp.kv_heads, hp.head_dim, len);
    report("attention (20 positions, 2 pages)", rel(&m.down(m.att.ptr, q.len())?, &reference));

    let (gv, uv) = (rng.vec(hp.ffn), rng.vec(hp.ffn));
    let (gb, ub) = (m.up(&gv)?, m.up(&uv)?);
    launch!(m.gpu.stream, &m.gpu.silu_mul, cfg(((hp.ffn as u32).div_ceil(256), 1), (256, 1), 0), (
        g_ = gb.ptr, u_ = ub.ptr, o = m.ff.ptr, n = hp.ffn as i32, ld = hp.ffn as i32,
    ))?;
    report("silu_mul", rel(&m.down(m.ff.ptr, hp.ffn)?, &cpu::silu_mul(&gv, &uv)));

    // The whole model on both: the prompt but its last token as one batch (logits
    // at every position), then the last token alone, as when answering.
    let tokens = m.encode("The capital of France is");
    let mut pool = m.pages();
    let pages = pool.take(tokens.len().div_ceil(PAGE)).ok_or("KV pool too small")?;
    let mut gpu_logits = Vec::new();
    let head = tokens.len() - 1;
    let rows: Vec<Row> = (0..head).map(|pos| Row { token: tokens[pos], pos, pages: &pages, logits: true }).collect();
    let got = m.step(&rows)?;
    for j in 0..got {
        gpu_logits.push(m.logits_row(j)?);
    }
    m.step(&[Row { token: tokens[head], pos: head, pages: &pages, logits: true }])?;
    gpu_logits.push(m.logits_row(0)?);
    let mut kcache = vec![Vec::new(); hp.layers];
    let mut vcache = vec![Vec::new(); hp.layers];
    let mut agree = 0;
    let mut worst = 0f64;
    for (pos, &tok) in tokens.iter().enumerate() {
        let gpu = &gpu_logits[pos];
        let reference = cpu_forward(&m, &bytes, &floats, factors.as_deref(), tok, pos, &mut kcache, &mut vcache)?;
        worst = worst.max(rel(gpu, &reference[..gpu.len()]));
        agree += (cpu::argmax(gpu) == cpu::argmax(&reference[..gpu.len()])) as usize;
    }
    report(&format!("forward, {} tokens: logits", tokens.len()), worst);
    let all = agree == tokens.len();
    ok &= all;
    println!("  {:<34} {agree}/{} positions agree  {}", "forward: next-token argmax", tokens.len(), if all { "ok" } else { "FAIL" });
    println!("{}", if ok { "check passed" } else { "check FAILED" });
    Ok(ok)
}

/// The model on the CPU, from the file's bytes: the reference for `Model::step`.
#[allow(clippy::too_many_arguments)]
fn cpu_forward<'a>(
    m: &Model,
    bytes: &dyn Fn(&str) -> R<(&'a Tensor, &'a [u8])>,
    floats: &dyn Fn(&str) -> R<Vec<f32>>,
    factors: Option<&[f32]>,
    token: u32,
    pos: usize,
    kcache: &mut [Vec<f32>],
    vcache: &mut [Vec<f32>],
) -> R<Vec<f32>> {
    let hp = &m.hp;
    let mv = |name: &str, x: &[f32]| -> R<Vec<f32>> {
        let (t, b) = bytes(name)?;
        let (cols, rows) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
        let (vals, bb) = t.dtype.block().ok_or("type")?;
        Ok(cpu::matvec(t.dtype, b, rows, cols, (cols as u64 / vals * bb) as usize, x))
    };
    let (t, b) = bytes("token_embd.weight")?;
    let cols = t.dims[0] as usize;
    let rb = (cols as u64 / t.dtype.block().ok_or("type")?.0 * t.dtype.block().ok_or("type")?.1) as usize;
    let mut x = vec![0f32; cols];
    cpu::dequant_row(t.dtype, &b[token as usize * rb..(token as usize + 1) * rb], cols, &mut x);
    let (q_dim, kv_dim) = (hp.heads * hp.head_dim, hp.kv_heads * hp.head_dim);
    for l in 0..hp.layers {
        let p = |n: &str| format!("blk.{l}.{n}");
        let xn = cpu::rmsnorm(&x, &floats(&p("attn_norm.weight"))?, hp.eps);
        let (mut q, mut k, mut v) = if m.layers[l].qkv.len() == 1 {
            let all = mv(&p("attn_qkv.weight"), &xn)?;
            (all[..q_dim].to_vec(), all[q_dim..q_dim + kv_dim].to_vec(), all[q_dim + kv_dim..].to_vec())
        } else {
            (mv(&p("attn_q.weight"), &xn)?, mv(&p("attn_k.weight"), &xn)?, mv(&p("attn_v.weight"), &xn)?)
        };
        if !m.layers[l].bias.is_empty() {
            for (vec, n) in [(&mut q, "attn_q.bias"), (&mut k, "attn_k.bias"), (&mut v, "attn_v.bias")] {
                for (a, b) in vec.iter_mut().zip(floats(&p(n))?) {
                    *a += b;
                }
            }
        }
        cpu::rope(&mut q, hp.heads, hp.head_dim, hp.rot_dim, pos, hp.theta, factors, hp.neox);
        cpu::rope(&mut k, hp.kv_heads, hp.head_dim, hp.rot_dim, pos, hp.theta, factors, hp.neox);
        kcache[l].extend_from_slice(&k);
        vcache[l].extend_from_slice(&v);
        let att = cpu::attention(&q, &kcache[l], &vcache[l], hp.heads, hp.kv_heads, hp.head_dim, pos + 1);
        for (a, b) in x.iter_mut().zip(mv(&p("attn_output.weight"), &att)?) {
            *a += b;
        }
        let xn = cpu::rmsnorm(&x, &floats(&p("ffn_norm.weight"))?, hp.eps);
        let (gate, up) = if m.layers[l].gate_up.len() == 1 {
            let all = mv(&p("ffn_up.weight"), &xn)?;
            (all[..hp.ffn].to_vec(), all[hp.ffn..].to_vec())
        } else {
            (mv(&p("ffn_gate.weight"), &xn)?, mv(&p("ffn_up.weight"), &xn)?)
        };
        for (a, b) in x.iter_mut().zip(mv(&p("ffn_down.weight"), &cpu::silu_mul(&gate, &up))?) {
            *a += b;
        }
    }
    let xn = cpu::rmsnorm(&x, &floats("output_norm.weight")?, hp.eps);
    mv(if m.out.is_some() { "output.weight" } else { "token_embd.weight" }, &xn)
}
