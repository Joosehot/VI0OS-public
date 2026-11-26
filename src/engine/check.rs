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

/// `x` rounded to the nearest f16 (ties to even), as `cvt.rn.f16.f32` does.
fn f16_round(x: f32) -> f32 {
    let sign = x.to_bits() & 0x8000_0000;
    let a = x.abs();
    let r = if a >= 65520.0 {
        f32::INFINITY
    } else if a < 6.103_515_6e-5 {
        let q = 5.960_464_5e-8f32; // the smallest subnormal f16
        (a / q).round_ties_even() * q
    } else {
        let bits = a.to_bits();
        f32::from_bits((bits + 0x0fff + ((bits >> 13) & 1)) & !0x1fff)
    };
    f32::from_bits(sign | r.to_bits())
}

/// A row's bytes in the file (VRAM rows can be padded).
fn file_row_bytes(t: &Tensor) -> usize {
    let (vals, bytes) = t.dtype.block().unwrap_or((1, 4));
    (t.dims[0] / vals * bytes) as usize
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
        let reference = cpu::matvec(t.dtype, b, w.rows as usize, w.cols as usize, file_row_bytes(t), &x);
        report(&format!("matvec {name} {:?}", t.dtype), rel(&gpu, &reference));
        // How fast the weights stream through: decoding one token is bound by this.
        let reps = 50;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            m.matmul(w, xb.ptr, w.cols as usize, y.ptr, w.rows as usize, 1, false)?;
        }
        m.gpu.stream.synchronize().map_err(err)?;
        let gbs = (w.rows as u64 * w.row_bytes * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9;
        println!("  {:<34} {gbs:.0} GB/s", "");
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
            let reference = cpu::matvec(t.dtype, b, rows, cols, file_row_bytes(t), &x[c * cols..(c + 1) * cols]);
            worst = worst.max(rel(&gpu[c * rows..(c + 1) * rows], &reference));
        }
        report(&format!("matmul {name}, {n} rows"), worst);
    }

    // 200 rows (two column tiles) go to the Tensor Cores: against a reference that rounds the weights and
    // x to f16 as the kernel does (it must agree to f32 sums), and against plain f32.
    for (name, w) in &mats {
        let (t, b) = bytes(name)?;
        let (cols, rows, n) = (w.cols as usize, w.rows as usize, 200);
        let x = rng.vec(n * cols);
        let (xb, y) = (m.up(&x)?, m.up(&vec![0f32; n * rows])?);
        m.matmul(w, xb.ptr, cols, y.ptr, rows, n, false)?;
        let gpu = m.down(y.ptr, n * rows)?;
        let rb = file_row_bytes(t);
        let mut wf = vec![0f32; cols];
        let (mut worst16, mut worst32) = (0f64, 0f64);
        let check_cols = [0, 7, 8, 127, 128, 199];
        let mut ref16 = vec![vec![0f32; rows]; check_cols.len()];
        let mut ref32 = vec![vec![0f32; rows]; check_cols.len()];
        for r in 0..rows {
            cpu::dequant_row(t.dtype, &b[r * rb..(r + 1) * rb], cols, &mut wf);
            for (j, &c) in check_cols.iter().enumerate() {
                let xc = &x[c * cols..(c + 1) * cols];
                let (mut s16, mut s32) = (0f64, 0f64);
                for i in 0..cols {
                    s16 += f16_round(wf[i]) as f64 * f16_round(xc[i]) as f64;
                    s32 += wf[i] as f64 * xc[i] as f64;
                }
                ref16[j][r] = s16 as f32;
                ref32[j][r] = s32 as f32;
            }
        }
        for (j, &c) in check_cols.iter().enumerate() {
            worst16 = worst16.max(rel(&gpu[c * rows..(c + 1) * rows], &ref16[j]));
            worst32 = worst32.max(rel(&gpu[c * rows..(c + 1) * rows], &ref32[j]));
        }
        report(&format!("tensor cores {name}, {n} rows"), worst16);
        println!("  {:<34} against plain f32: {worst32:.2e}", "");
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
    let rb = file_row_bytes(t);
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

    // A prompt long enough for the Tensor Cores (TC_FROM rows or more in one step):
    // its inputs are f16, so its logits are held to f16's precision, not f32's.
    {
        let long = m.encode("The capital of France is Paris, the capital of Italy is Rome, and the capital of Spain is");
        let pages2 = pool.take(long.len().div_ceil(PAGE)).ok_or("KV pool too small")?;
        let rows: Vec<Row> = (0..long.len()).map(|pos| Row { token: long[pos], pos, pages: &pages2, logits: true }).collect();
        let got = m.step(&rows)?;
        let (mut kc, mut vc) = (vec![Vec::new(); hp.layers], vec![Vec::new(); hp.layers]);
        let (mut agree, mut worst) = (0, 0f64);
        for (pos, &tok) in long.iter().enumerate().take(got) {
            let gpu = m.logits_row(pos)?;
            let reference = cpu_forward(&m, &bytes, &floats, factors.as_deref(), tok, pos, &mut kc, &mut vc)?;
            worst = worst.max(rel(&gpu, &reference[..gpu.len()]));
            agree += (cpu::argmax(&gpu) == cpu::argmax(&reference[..gpu.len()])) as usize;
        }
        let pass = worst < 2e-2 && agree == got;
        ok &= pass;
        println!(
            "  {:<34} max rel diff {worst:.2e} (f16 inputs), {agree}/{got} argmax agree  {}",
            format!("forward, {got} tokens on Tensor Cores"),
            if pass { "ok" } else { "FAIL" }
        );
        pool.give(pages2);
    }

    // Where one decoding step's time goes: the whole step against its matrix products alone.
    let reps = 20;
    let row = [Row { token: tokens[head], pos: head, pages: &pages, logits: true }];
    let time = |f: &dyn Fn() -> R<()>| -> R<f64> {
        f()?;
        m.gpu.stream.synchronize().map_err(err)?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            f()?;
        }
        m.gpu.stream.synchronize().map_err(err)?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / reps as f64)
    };
    let step = time(&|| m.step(&row).and_then(|_| m.argmax(1)).map(|_| ()))?;
    // Registers and spills (local memory) of the matrix kernels for this model's types.
    for (dtype, fs) in &m.gpu.matmul {
        let wide = m.gpu.wide.get(dtype);
        let all = fs.iter().zip(["mm8", "mv4", "mv1", "tc", "tcs"]).chain(wide.into_iter().zip(["mw"]));
        let line: Vec<String> = all
            .map(|(f, name)| format!("{name} {} regs {} B local", f.num_regs().unwrap_or(-1), f.local_size_bytes().unwrap_or(-1)))
            .collect();
        if g.tensors.values().any(|t| t.dtype == *dtype) {
            println!("    {dtype:?}: {}", line.join(", "));
        }
    }
    // One big matrix alone, 1 and 8 columns.
    {
        let w = &m.layers[0].gate_up[0];
        for n in [1usize, 2, 4, 8] {
            let ms = time(&|| m.matmul(w, m.xn.ptr, hp.embd, m.gu.ptr, 2 * hp.ffn, n, false))?;
            println!("    {:?} {}x{} with {n} columns: {ms:.3} ms", w.dtype, w.rows, w.cols);
        }
    }
    // Eight rows at once, as when eight sequences answer together.
    let eight: Vec<Row> = (0..8).map(|i| Row { token: tokens[i % tokens.len()], pos: i, pages: &pages, logits: true }).collect();
    let step8 = time(&|| m.step(&eight).and_then(|_| m.argmax(8)).map(|_| ()))?;
    println!("  step of 8 rows {step8:.2} ms ({:.0} tok/s in all)", 8e3 / step8);

    let (bytes_all, mats_ms) = {
        let mut all: Vec<&Mat> = Vec::new();
        for l in &m.layers {
            all.extend(l.qkv.iter().chain([&l.wo]).chain(l.gate_up.iter()).chain([&l.down]));
        }
        all.push(m.out_mat());
        let total: u64 = all.iter().map(|w| w.rows as u64 * w.row_bytes).sum();
        let ms = time(&|| {
            for w in &all {
                let out = if w.rows as usize > hp.embd { m.logits.ptr } else { m.xs.ptr };
                m.matmul(w, m.xn.ptr, w.cols as usize, out, w.rows as usize, 1, false)?;
            }
            Ok(())
        })?;
        (total, ms)
    };
    println!(
        "  decode step {step:.2} ms ({:.0} tok/s); its matrix products alone {mats_ms:.2} ms ({:.0} GB/s of {:.2} GB)",
        1e3 / step,
        bytes_all as f64 / mats_ms / 1e6,
        bytes_all as f64 / 1e9
    );
    // The ceiling: the same bytes read with nothing else done to them.
    let read_ms = time(&|| {
        for l in &m.layers {
            for w in l.qkv.iter().chain([&l.wo]).chain(l.gate_up.iter()).chain([&l.down]) {
                let n16 = (w.rows as u64 * w.row_bytes / 16) as i64;
                launch!(m.gpu.stream, &m.gpu.read_only, cfg((46 * 16, 1), (256, 1), 0), (
                    p = w.buf.ptr, n = n16, o = m.best.ptr,
                ))?;
            }
        }
        let out = m.out_mat();
        launch!(m.gpu.stream, &m.gpu.read_only, cfg((46 * 16, 1), (256, 1), 0), (
            p = out.buf.ptr, n = (out.rows as u64 * out.row_bytes / 16) as i64, o = m.best.ptr,
        ))
    })?;
    println!("  the same bytes only read: {read_ms:.2} ms ({:.0} GB/s)", bytes_all as f64 / read_ms / 1e6);
    {
        let out = m.out_mat();
        let bytes = out.rows as u64 * out.row_bytes;
        for blocks in [46 * 4, 46 * 16, 46 * 64] {
            let ms = time(&|| {
                launch!(m.gpu.stream, &m.gpu.read_only, cfg((blocks, 1), (256, 1), 0), (
                    p = out.buf.ptr, n = (bytes / 16) as i64, o = m.best.ptr,
                ))
            })?;
            println!("  one buffer of {:.2} GB only read, {blocks} blocks: {:.0} GB/s", bytes as f64 / 1e9, bytes as f64 / ms / 1e6);
        }
    }
    // The same products by type and shape, each group read once per pass (so from VRAM, not the cache).
    let mut groups: Vec<((DType, u32, u32), Vec<&Mat>)> = Vec::new();
    for l in &m.layers {
        for w in l.qkv.iter().chain([&l.wo]).chain(l.gate_up.iter()).chain([&l.down]) {
            match groups.iter_mut().find(|g| g.0 == (w.dtype, w.rows, w.cols)) {
                Some(g) => g.1.push(w),
                None => groups.push(((w.dtype, w.rows, w.cols), vec![w])),
            }
        }
    }
    for ((dtype, rows, cols), ws) in &groups {
        let total: u64 = ws.iter().map(|w| w.rows as u64 * w.row_bytes).sum();
        let ms = time(&|| {
            for w in ws {
                let out = if w.rows as usize > hp.embd { m.logits.ptr } else { m.xs.ptr };
                m.matmul(w, m.xn.ptr, w.cols as usize, out, w.rows as usize, 1, false)?;
            }
            Ok(())
        })?;
        println!("    {dtype:?} {rows}x{cols} x{}: {ms:.2} ms, {:.0} GB/s", ws.len(), total as f64 / ms / 1e6);
    }
    // The other ops of a step, each run once per layer as in a step.
    let (q_dim, kv_dim) = (hp.heads * hp.head_dim, hp.kv_heads * hp.head_dim);
    let qkv_dim = q_dim + 2 * kv_dim;
    let layers = hp.layers;
    let posb = m.up_i32(&[head as i32])?;
    let slotb = m.up_i32(&[(pages[head / PAGE] as usize * PAGE + head % PAGE) as i32])?;
    let tableb = m.up_i32(&pages.iter().map(|&p| p as i32).collect::<Vec<_>>())?;
    let s = &m.gpu.stream;
    let l = &m.layers[0];
    let ops: Vec<(&str, Box<dyn Fn() -> R<()>>)> = vec![
        ("rmsnorm x2", Box::new(|| {
            m.rmsnorm(m.x.ptr, l.attn_norm.ptr, m.xn.ptr, 1)?;
            m.rmsnorm(m.x.ptr, l.ffn_norm.ptr, m.xn.ptr, 1)
        })),
        ("rope q+k", Box::new(|| {
            m.rope(m.qkv.ptr, hp.heads, qkv_dim, posb.ptr, 1)?;
            m.rope(m.qkv.ptr + 4 * q_dim as u64, hp.kv_heads, qkv_dim, posb.ptr, 1)
        })),
        ("kv_store", Box::new(|| {
            let (k, v) = (m.qkv.ptr + 4 * q_dim as u64, m.qkv.ptr + 4 * (q_dim + kv_dim) as u64);
            launch!(s, &m.gpu.kv_store, cfg(((kv_dim as u32).div_ceil(256), 1), (256, 1), 0), (
                k_ = k, v_ = v, kc = l.kcache.ptr, vc = l.vcache.ptr, sl = slotb.ptr, kvd = kv_dim as i32, ld = qkv_dim as i32,
            ))
        })),
        ("attention", Box::new(|| {
            launch!(s, &m.gpu.attention, cfg((hp.heads as u32, 1), (128, 1), ((head + 1) * 4) as u32), (
                q_ = m.qkv.ptr, kc = l.kcache.ptr, vc = l.vcache.ptr, o = m.att.ptr, h = hp.heads as i32,
                kvh = hp.kv_heads as i32, hd = hp.head_dim as i32, p = posb.ptr, tb = tableb.ptr, mp = m.pages as i32,
                ldq = qkv_dim as i32, sc = 1.0f32,
            ))
        })),
        ("silu_mul", Box::new(|| {
            launch!(s, &m.gpu.silu_mul, cfg(((hp.ffn as u32).div_ceil(256), 1), (256, 1), 0), (
                g = m.gu.ptr, u = m.gu.ptr + 4 * hp.ffn as u64, o = m.ff.ptr, len = hp.ffn as i32, ld = 2 * hp.ffn as i32,
            ))
        })),
        ("bias x3", Box::new(|| {
            if let [bq, bk, bv] = l.bias.as_slice() {
                m.add_rows(m.qkv.ptr, bq.ptr, q_dim, qkv_dim, 1)?;
                m.add_rows(m.qkv.ptr, bk.ptr, kv_dim, qkv_dim, 1)?;
                m.add_rows(m.qkv.ptr, bv.ptr, kv_dim, qkv_dim, 1)?;
            }
            Ok(())
        })),
    ];
    for (name, op) in &ops {
        let ms = time(&|| (0..layers).try_for_each(|_| op()))?;
        println!("    {name} x{layers} layers: {ms:.2} ms");
    }
    let ms = time(&|| m.argmax(1).map(|_| ()))?;
    println!("    argmax + copy back: {ms:.2} ms");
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
