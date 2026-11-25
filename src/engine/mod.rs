//! VI0OS's own inference engine: GGUF weights on the GPU, kernels compiled with
//! NVRTC, one token per forward pass. Llama, Qwen2 and Phi-3 decoder layouts.
pub mod reference;
pub mod server;
pub mod tokenizer;
pub use check::run as check;

use crate::gguf::{DType, Gguf, Tensor, Value};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokenizer::Tokenizer;

type R<T> = Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Launches a kernel with named arguments that live until the launch.
macro_rules! launch {
    ($s:expr, $f:expr, $cfg:expr, ($($a:ident = $v:expr),* $(,)?)) => {{
        $(let $a = $v;)*
        let mut b = $s.launch_builder($f);
        $(b.arg(&$a);)*
        unsafe { b.launch($cfg) }.map(|_| ()).map_err(err)
    }};
}

mod check;

fn cfg(grid: u32, block: (u32, u32), shared: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block.0, block.1, 1), shared_mem_bytes: shared }
}

pub struct Gpu {
    _ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    matvec: HashMap<DType, CudaFunction>,
    getrow: HashMap<DType, CudaFunction>,
    rmsnorm: CudaFunction,
    rope: CudaFunction,
    attention: CudaFunction,
    silu_mul: CudaFunction,
    add: CudaFunction,
    argmax: CudaFunction,
}

const TYPES: [(DType, &str); 6] = [
    (DType::Q4K, "q4k"),
    (DType::Q5K, "q5k"),
    (DType::Q6K, "q6k"),
    (DType::Q8_0, "q8_0"),
    (DType::F32, "f32"),
    (DType::F16, "f16"),
];

impl Gpu {
    pub fn open(device: usize) -> R<Gpu> {
        let ctx = CudaContext::new(device).map_err(err)?;
        // One stream: cudarc's cross-stream event tracking is pure overhead here.
        unsafe { ctx.disable_event_tracking() };
        let (major, minor) = ctx.compute_capability().map_err(err)?;
        let arch: &'static str = Box::leak(format!("compute_{major}{minor}").into_boxed_str());
        let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), use_fast_math: Some(true), ..Default::default() };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(include_str!("kernels.cu"), opts).map_err(|e| format!("NVRTC: {e:?}"))?;
        let m = ctx.load_module(ptx).map_err(err)?;
        let f = |n: &str| m.load_function(n).map_err(|e| format!("{n}: {e}"));
        let mut matvec = HashMap::new();
        let mut getrow = HashMap::new();
        for (t, name) in TYPES {
            matvec.insert(t, f(&format!("matvec_{name}"))?);
            getrow.insert(t, f(&format!("getrow_{name}"))?);
        }
        Ok(Gpu {
            stream: ctx.default_stream(),
            matvec,
            getrow,
            rmsnorm: f("rmsnorm")?,
            rope: f("rope")?,
            attention: f("attention")?,
            silu_mul: f("silu_mul")?,
            add: f("add")?,
            argmax: f("argmax")?,
            _ctx: ctx,
        })
    }
}

/// A device buffer and its raw address (kernels take raw addresses).
struct Buf {
    _mem: CudaSlice<u8>,
    ptr: u64,
}

impl Buf {
    fn new(s: &Arc<CudaStream>, mem: CudaSlice<u8>) -> Buf {
        let ptr = mem.device_ptr(s).0;
        Buf { _mem: mem, ptr }
    }
    fn zeros(s: &Arc<CudaStream>, bytes: usize) -> R<Buf> {
        Ok(Buf::new(s, s.alloc_zeros::<u8>(bytes).map_err(err)?))
    }
}

/// Weights go to VRAM through two pinned staging buffers: while the GPU's DMA
/// engine copies one, the CPU fills the other from the file (in RAM when warm).
struct Uploader {
    stream: Arc<CudaStream>,
    bufs: [cudarc::driver::PinnedHostSlice<u8>; 2],
    done: [cudarc::driver::CudaEvent; 2],
    cur: usize,
}

const STAGE: usize = 32 << 20;

impl Uploader {
    fn new(gpu: &Gpu) -> R<Uploader> {
        let ctx = gpu.stream.context();
        let pinned = || unsafe { ctx.alloc_pinned::<u8>(STAGE) }.map_err(err);
        let event = || ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC)).map_err(err);
        Ok(Uploader { stream: gpu.stream.clone(), bufs: [pinned()?, pinned()?], done: [event()?, event()?], cur: 0 })
    }

    /// A new device buffer holding `len` bytes of `file` from `offset`. Plain large
    /// reads (no memory map): page faults on a mapping cost more than the copy.
    fn upload(&mut self, file: &std::fs::File, offset: u64, len: usize) -> R<Buf> {
        let mem = unsafe { self.stream.alloc::<u8>(len.max(1)) }.map_err(err)?;
        let buf = Buf::new(&self.stream, mem);
        let mut done = 0;
        while done < len {
            let n = STAGE.min(len - done);
            let (b, e) = (&mut self.bufs[self.cur], &self.done[self.cur]);
            e.synchronize().map_err(err)?; // this buffer's previous copy has finished
            let host = unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().map_err(err)?, n) };
            read_at(file, host, offset + done as u64)?;
            let dst = buf.ptr + done as u64;
            done += n;
            unsafe { cudarc::driver::result::memcpy_htod_async(dst, &*host, self.stream.cu_stream()) }.map_err(err)?;
            e.record(&self.stream).map_err(err)?;
            self.cur ^= 1;
        }
        Ok(buf)
    }
}

/// Reads a large buffer with four threads: one thread copying out of the OS
/// file cache stops near 3 GB/s, well below what PCIe takes.
fn read_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> R<()> {
    const PART: usize = 8 << 20;
    if buf.len() <= PART {
        return read_one(file, buf, offset);
    }
    std::thread::scope(|s| {
        let jobs: Vec<_> = buf
            .chunks_mut(PART)
            .enumerate()
            .map(|(i, part)| s.spawn(move || read_one(file, part, offset + (i * PART) as u64)))
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().unwrap_or_else(|_| Err("reader thread panicked".into())))
    })
}

fn read_one(file: &std::fs::File, buf: &mut [u8], offset: u64) -> R<()> {
    let mut got = 0;
    while got < buf.len() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, &mut buf[got..], offset + got as u64);
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, &mut buf[got..], offset + got as u64);
        match n.map_err(err)? {
            0 => return Err("model file ended early".into()),
            k => got += k,
        }
    }
    Ok(())
}

struct Mat {
    buf: Buf,
    dtype: DType,
    rows: u32,
    cols: u32,
    row_bytes: u64,
}

struct Layer {
    attn_norm: Buf,
    ffn_norm: Buf,
    /// Either one fused [q|k|v] matrix or three.
    qkv: Vec<Mat>,
    bias: Vec<Buf>,
    wo: Mat,
    /// Either one fused [gate|up] matrix or two.
    gate_up: Vec<Mat>,
    down: Mat,
    kcache: Buf,
    vcache: Buf,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Arch {
    Llama,
    Qwen2,
    Phi3,
}

pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

pub struct Hyper {
    pub arch: Arch,
    pub layers: usize,
    pub embd: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
    pub rot_dim: usize,
    pub neox: bool,
    pub ctx: usize,
}

pub struct Model {
    pub gpu: Gpu,
    pub hp: Hyper,
    pub tok: Tokenizer,
    embd: Mat,
    out: Option<Mat>,
    out_norm: Buf,
    rope_factors: Option<Buf>,
    layers: Vec<Layer>,
    x: Buf,
    xn: Buf,
    qkv: Buf,
    att: Buf,
    gu: Buf,
    ff: Buf,
    logits: Buf,
    best: Buf,
    pub bos: Option<u32>,
    pub stops: Vec<u32>,
}

impl Model {
    /// Loads a GGUF model onto the GPU with a KV cache of `ctx` positions.
    pub fn load(path: &Path, ctx: usize, gpu: Gpu) -> R<Model> {
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path)?;
        trace("gguf header", t0);
        let arch = match g.arch() {
            "llama" => Arch::Llama,
            "qwen2" => Arch::Qwen2,
            "phi3" => Arch::Phi3,
            a => return Err(format!("architecture {a:?} not supported")),
        };
        let num = |k: &str| g.num(k).ok_or(format!("missing {}.{k}", g.arch()));
        let embd = num("embedding_length")? as usize;
        let heads = num("attention.head_count")? as usize;
        let head_dim = g.num("attention.key_length").map_or(embd / heads, |v| v as usize);
        let tok = Tokenizer::from_gguf(&g)?;
        trace("tokenizer", t0);
        let hp = Hyper {
            arch,
            layers: num("block_count")? as usize,
            embd,
            heads,
            kv_heads: g.num("attention.head_count_kv").map_or(heads, |v| v as usize),
            head_dim,
            ffn: num("feed_forward_length")? as usize,
            vocab: tok.vocab(),
            eps: num("attention.layer_norm_rms_epsilon")? as f32,
            theta: g.num("rope.freq_base").unwrap_or(10000.0) as f32,
            rot_dim: g.num("rope.dimension_count").map_or(head_dim, |v| v as usize),
            neox: arch != Arch::Llama,
            ctx,
        };
        let file = std::fs::File::open(path).map_err(err)?;
        let s = gpu.stream.clone();
        let up = std::cell::RefCell::new(Uploader::new(&gpu)?);
        let size = file.metadata().map_err(err)?.len();
        let raw = |t: &Tensor| -> R<Buf> {
            if t.offset + t.bytes > size {
                return Err("tensor outside the file".into());
            }
            up.borrow_mut().upload(&file, t.offset, t.bytes as usize)
        };
        let tensor = |name: &str| g.tensors.get(name).ok_or(format!("missing tensor {name}"));
        let mat = |name: &str| -> R<Mat> {
            let t = tensor(name)?;
            let (vals, bytes) = t.dtype.block().ok_or(format!("{name}: type {:?} not supported", t.dtype))?;
            let (cols, rows) = (t.dims[0], t.dims.get(1).copied().unwrap_or(1));
            Ok(Mat { buf: raw(t)?, dtype: t.dtype, rows: rows as u32, cols: cols as u32, row_bytes: cols / vals * bytes })
        };
        let vec = |name: &str| -> R<Buf> {
            let t = tensor(name)?;
            if t.dtype != DType::F32 {
                return Err(format!("{name}: expected F32, got {:?}", t.dtype));
            }
            raw(t)
        };
        let kv_dim = hp.kv_heads * hp.head_dim;
        let mut layers = Vec::with_capacity(hp.layers);
        for l in 0..hp.layers {
            let p = |n: &str| format!("blk.{l}.{n}");
            let qkv = match g.tensors.contains_key(&p("attn_qkv.weight")) {
                true => vec![mat(&p("attn_qkv.weight"))?],
                false => vec![mat(&p("attn_q.weight"))?, mat(&p("attn_k.weight"))?, mat(&p("attn_v.weight"))?],
            };
            let bias = match g.tensors.contains_key(&p("attn_q.bias")) {
                true => vec![vec(&p("attn_q.bias"))?, vec(&p("attn_k.bias"))?, vec(&p("attn_v.bias"))?],
                false => vec![],
            };
            let gate_up = match g.tensors.contains_key(&p("ffn_gate.weight")) {
                true => vec![mat(&p("ffn_gate.weight"))?, mat(&p("ffn_up.weight"))?],
                false => vec![mat(&p("ffn_up.weight"))?],
            };
            layers.push(Layer {
                attn_norm: vec(&p("attn_norm.weight"))?,
                ffn_norm: vec(&p("ffn_norm.weight"))?,
                qkv,
                bias,
                wo: mat(&p("attn_output.weight"))?,
                gate_up,
                down: mat(&p("ffn_down.weight"))?,
                kcache: Buf::zeros(&s, ctx * kv_dim * 4)?,
                vcache: Buf::zeros(&s, ctx * kv_dim * 4)?,
            });
        }
        trace("layers", t0);
        let rope_factors = ["rope_freqs.weight", "rope_factors_short.weight"]
            .iter()
            .find(|n| g.tensors.contains_key(**n))
            .map(|n| vec(n))
            .transpose()?;
        let q_dim = hp.heads * hp.head_dim;
        let f32s = |n: usize| Buf::zeros(&s, n * 4);
        let special = |k: &str| g.meta.get(&format!("tokenizer.ggml.{k}")).and_then(Value::u).map(|v| v as u32);
        let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").map_or(arch == Arch::Llama, |v| matches!(v, Value::Bool(true)));
        let mut stops: Vec<u32> = ["<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|end|>"]
            .iter()
            .filter_map(|t| tok.id(t))
            .collect();
        stops.extend(special("eos_token_id"));
        let m = Model {
            embd: mat("token_embd.weight")?,
            out: g.tensors.contains_key("output.weight").then(|| mat("output.weight")).transpose()?,
            out_norm: vec("output_norm.weight")?,
            rope_factors,
            layers,
            x: f32s(hp.embd)?,
            xn: f32s(hp.embd)?,
            qkv: f32s(q_dim + 2 * kv_dim)?,
            att: f32s(q_dim)?,
            gu: f32s(2 * hp.ffn)?,
            ff: f32s(hp.ffn)?,
            logits: f32s(hp.vocab)?,
            best: Buf::zeros(&s, 4)?,
            bos: if add_bos { special("bos_token_id") } else { None },
            stops,
            hp,
            tok,
            gpu,
        };
        m.gpu.stream.synchronize().map_err(err)?;
        trace("weights uploaded", t0);
        Ok(m)
    }

    fn matvec(&self, w: &Mat, x: u64, y: u64, acc: bool) -> R<()> {
        let f = &self.gpu.matvec[&w.dtype];
        launch!(self.gpu.stream, f, cfg(w.rows.div_ceil(8), (32, 8), 0), (
            w_ = w.buf.ptr, x_ = x, y_ = y, rows = w.rows as i32, cols = w.cols as i32,
            rb = w.row_bytes as i64, a = acc as i32,
        ))
    }

    fn rmsnorm(&self, x: u64, w: u64, out: u64) -> R<()> {
        launch!(self.gpu.stream, &self.gpu.rmsnorm, cfg(1, (1024, 1), 0), (
            x_ = x, w_ = w, o = out, n = self.hp.embd as i32, eps = self.hp.eps,
        ))
    }

    fn add(&self, x: u64, y: u64, n: usize) -> R<()> {
        launch!(self.gpu.stream, &self.gpu.add, cfg((n as u32).div_ceil(256), (256, 1), 0), (x_ = x, y_ = y, n_ = n as i32))
    }

    fn rope(&self, v: u64, heads: usize, pos: usize) -> R<()> {
        let hp = &self.hp;
        let pairs = (heads * hp.rot_dim / 2) as u32;
        launch!(self.gpu.stream, &self.gpu.rope, cfg(pairs.div_ceil(128), (128, 1), 0), (
            v_ = v, h = heads as i32, hd = hp.head_dim as i32, rd = hp.rot_dim as i32, p = pos as i32,
            th = hp.theta, fac = self.rope_factors.as_ref().map_or(0u64, |b| b.ptr), nx = hp.neox as i32, ms = 1.0f32,
        ))
    }

    /// Runs one token at `pos` through the model; the logits land in `self.logits`.
    pub fn forward(&self, token: u32, pos: usize) -> R<()> {
        let hp = &self.hp;
        if pos >= hp.ctx {
            return Err(format!("context full ({} positions)", hp.ctx));
        }
        let s = &self.gpu.stream;
        let (q_dim, kv_dim) = (hp.heads * hp.head_dim, hp.kv_heads * hp.head_dim);
        let (q, k, v) = (self.qkv.ptr, self.qkv.ptr + 4 * q_dim as u64, self.qkv.ptr + 4 * (q_dim + kv_dim) as u64);
        let e = &self.embd;
        launch!(s, &self.gpu.getrow[&e.dtype], cfg(e.cols.div_ceil(256), (256, 1), 0), (
            w = e.buf.ptr, o = self.x.ptr, r = token as i32, c = e.cols as i32, rb = e.row_bytes as i64,
        ))?;
        for l in &self.layers {
            self.rmsnorm(self.x.ptr, l.attn_norm.ptr, self.xn.ptr)?;
            match l.qkv.as_slice() {
                [fused] => self.matvec(fused, self.xn.ptr, q, false)?,
                [wq, wk, wv] => {
                    self.matvec(wq, self.xn.ptr, q, false)?;
                    self.matvec(wk, self.xn.ptr, k, false)?;
                    self.matvec(wv, self.xn.ptr, v, false)?;
                }
                _ => unreachable!(),
            }
            if let [bq, bk, bv] = l.bias.as_slice() {
                self.add(q, bq.ptr, q_dim)?;
                self.add(k, bk.ptr, kv_dim)?;
                self.add(v, bv.ptr, kv_dim)?;
            }
            self.rope(q, hp.heads, pos)?;
            self.rope(k, hp.kv_heads, pos)?;
            let slot = (pos * kv_dim * 4) as u64;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(l.kcache.ptr + slot, k, kv_dim * 4, s.cu_stream()).map_err(err)?;
                cudarc::driver::result::memcpy_dtod_async(l.vcache.ptr + slot, v, kv_dim * 4, s.cu_stream()).map_err(err)?;
            }
            let len = pos + 1;
            launch!(s, &self.gpu.attention, cfg(hp.heads as u32, (128, 1), (len * 4) as u32), (
                q_ = q, kc = l.kcache.ptr, vc = l.vcache.ptr, o = self.att.ptr, h = hp.heads as i32,
                kvh = hp.kv_heads as i32, hd = hp.head_dim as i32, n = len as i32, sc = 1.0 / (hp.head_dim as f32).sqrt(),
            ))?;
            self.matvec(&l.wo, self.att.ptr, self.x.ptr, true)?;
            self.rmsnorm(self.x.ptr, l.ffn_norm.ptr, self.xn.ptr)?;
            let up = self.gu.ptr + 4 * hp.ffn as u64;
            match l.gate_up.as_slice() {
                [fused] => self.matvec(fused, self.xn.ptr, self.gu.ptr, false)?,
                [gate, upm] => {
                    self.matvec(gate, self.xn.ptr, self.gu.ptr, false)?;
                    self.matvec(upm, self.xn.ptr, up, false)?;
                }
                _ => unreachable!(),
            }
            launch!(s, &self.gpu.silu_mul, cfg((hp.ffn as u32).div_ceil(256), (256, 1), 0), (
                g = self.gu.ptr, u = up, o = self.ff.ptr, n = hp.ffn as i32,
            ))?;
            self.matvec(&l.down, self.ff.ptr, self.x.ptr, true)?;
        }
        self.rmsnorm(self.x.ptr, self.out_norm.ptr, self.xn.ptr)?;
        self.matvec(self.out.as_ref().unwrap_or(&self.embd), self.xn.ptr, self.logits.ptr, false)
    }

    /// The most likely next token after the last `forward`.
    pub fn argmax(&self) -> R<u32> {
        let s = &self.gpu.stream;
        launch!(s, &self.gpu.argmax, cfg(1, (1024, 1), 0), (x = self.logits.ptr, n = self.hp.vocab as i32, o = self.best.ptr))?;
        let mut out = [0i32];
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut out, self.best.ptr, s.cu_stream()).map_err(err)? };
        s.synchronize().map_err(err)?;
        Ok(out[0] as u32)
    }

    /// The prompt for a chat, in this model's own template.
    pub fn chat_prompt(&self, messages: &[(String, String)]) -> String {
        let mut p = String::new();
        match self.hp.arch {
            Arch::Llama => {
                for (role, text) in messages {
                    p += &format!("<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>");
                }
                p += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            Arch::Qwen2 => {
                if messages.first().map_or(true, |m| m.0 != "system") {
                    p += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
                }
                for (role, text) in messages {
                    p += &format!("<|im_start|>{role}\n{text}<|im_end|>\n");
                }
                p += "<|im_start|>assistant\n";
            }
            Arch::Phi3 => {
                for (role, text) in messages {
                    p += &format!("<|{role}|>\n{text}<|end|>\n");
                }
                p += "<|assistant|>\n";
            }
        }
        p
    }

    /// Generates after `prompt`, handing text pieces to `emit` (which returns false to stop).
    /// Returns (completion tokens, finish reason).
    pub fn generate(&self, prompt: &[u32], p: &Params, mut emit: impl FnMut(&str) -> bool) -> R<(usize, &'static str)> {
        if prompt.is_empty() || prompt.len() >= self.hp.ctx {
            return Err(format!("prompt of {} tokens does not fit the context of {}", prompt.len(), self.hp.ctx));
        }
        for (pos, &t) in prompt.iter().enumerate() {
            self.forward(t, pos)?;
        }
        let mut rng = p.seed.max(1);
        let (mut bytes, mut shown) = (Vec::new(), 0);
        let mut n = 0;
        loop {
            let next = self.sample(p, &mut rng)?;
            if self.stops.contains(&next) {
                return Ok((n, "stop"));
            }
            n += 1;
            bytes.extend(self.tok.bytes(next));
            let valid = match std::str::from_utf8(&bytes[shown..]) {
                Ok(s) => s.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid > 0 {
                let piece = std::str::from_utf8(&bytes[shown..shown + valid]).unwrap_or("");
                if !emit(piece) {
                    return Ok((n, "stop"));
                }
                shown += valid;
            }
            let pos = prompt.len() + n - 1;
            if n >= p.max_tokens || pos + 1 >= self.hp.ctx {
                return Ok((n, "length"));
            }
            self.forward(next, pos)?;
        }
    }

    fn sample(&self, p: &Params, rng: &mut u64) -> R<u32> {
        if p.temperature <= 0.0 {
            return self.argmax();
        }
        let s = &self.gpu.stream;
        let mut logits = vec![0f32; self.hp.vocab];
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut logits, self.logits.ptr, s.cu_stream()).map_err(err)? };
        s.synchronize().map_err(err)?;
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        let k = 64.min(idx.len());
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        idx.truncate(k);
        idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let top = logits[idx[0] as usize];
        let w: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - top) / p.temperature).exp()).collect();
        let total: f32 = w.iter().sum();
        let (mut keep, mut acc) = (0, 0.0);
        while keep < w.len() && acc < p.top_p * total {
            acc += w[keep];
            keep += 1;
        }
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let mut x = (*rng >> 11) as f32 / (1u64 << 53) as f32 * acc;
        for i in 0..keep {
            if x < w[i] {
                return Ok(idx[i]);
            }
            x -= w[i];
        }
        Ok(idx[keep.saturating_sub(1)])
    }

    /// Tokens of a prompt, with BOS when the model wants one.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut t: Vec<u32> = self.bos.into_iter().collect();
        t.extend(self.tok.encode(text));
        t
    }
}

/// Load-phase timings on stderr when VI0OS_TRACE is set.
fn trace(what: &str, t0: std::time::Instant) {
    if std::env::var_os("VI0OS_TRACE").is_some() {
        eprintln!("[trace] {what}: {:.3}s", t0.elapsed().as_secs_f64());
    }
}
