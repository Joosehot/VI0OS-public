//! VI0OS's own inference engine: GGUF weights on the GPU, kernels compiled with
//! NVRTC, a batch of token rows per forward pass (prompt chunks and the next token
//! of many sequences at once) over a paged KV cache. Llama, Qwen2 and Phi-3 layouts.
pub mod profile;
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

/// KV-cache positions per page (PAGE in kernels.cu).
pub const PAGE: usize = 16;
/// Bytes added to each 210-byte Q6_K block in VRAM (224 = Q6K_BYTES in kernels.cu).
const Q6K_PAD: usize = 14;
/// From this many rows on, matrix products run on the Tensor Cores (f16 inputs,
/// f32 sums); below it, f32 on the ordinary cores.
pub const TC_FROM: usize = 9;
/// Shared memory of a Tensor Core block of `nb` columns (as, bs in kernels.cu).
const fn tc_smem(nb: usize) -> usize {
    (64 + nb) * (128 + 8) * 2
}
const TC_FROM_MINUS_1: usize = TC_FROM - 1;
/// Token rows in one forward pass at most; longer prompts go in chunks.
pub const MAX_ROWS: usize = 256;
/// Sequences decoded together at most (rows that produce logits in one pass).
pub const MAX_SEQS: usize = 64;

fn cfg(grid: (u32, u32), block: (u32, u32), shared: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block.0, block.1, 1), shared_mem_bytes: shared }
}

pub struct Gpu {
    _ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    /// Per type: [mm8, mv4, mv1, tc, tcs] (see kernels.cu).
    matmul: HashMap<DType, [CudaFunction; 5]>,
    /// Per K-quant type: one column with wide reads.
    wide: HashMap<DType, CudaFunction>,
    getrow: HashMap<DType, CudaFunction>,
    rmsnorm: CudaFunction,
    rope: CudaFunction,
    kv_store: CudaFunction,
    attention: CudaFunction,
    silu_mul: CudaFunction,
    add_rows: CudaFunction,
    gather: CudaFunction,
    argmax: CudaFunction,
    to_f16: CudaFunction,
    pub read_only: CudaFunction,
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
        let ptx = kernels_ptx(arch)?;
        let m = ctx.load_module(ptx).map_err(err)?;
        let f = |n: &str| m.load_function(n).map_err(|e| format!("{n}: {e}"));
        let mut matmul = HashMap::new();
        let mut getrow = HashMap::new();
        let mut wide = HashMap::new();
        for (t, name) in &TYPES[..3] {
            wide.insert(*t, f(&format!("mw_{name}"))?);
        }
        // The Tensor Core kernels take more shared memory than the default 48 KB.
        let tc = |name: String, smem: usize| -> R<CudaFunction> {
            let k = f(&name)?;
            k.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)
                .map_err(|e| format!("{name}: {e}"))?;
            Ok(k)
        };
        for (t, name) in TYPES {
            matmul.insert(t, [
                f(&format!("mm8_{name}"))?,
                f(&format!("mv4_{name}"))?,
                f(&format!("mv1_{name}"))?,
                tc(format!("tc_{name}"), tc_smem(128))?,
                tc(format!("tcs_{name}"), tc_smem(32))?,
            ]);
            getrow.insert(t, f(&format!("getrow_{name}"))?);
        }
        Ok(Gpu {
            stream: ctx.default_stream(),
            matmul,
            wide,
            getrow,
            rmsnorm: f("rmsnorm")?,
            rope: f("rope")?,
            kv_store: f("kv_store")?,
            attention: f("attention")?,
            silu_mul: f("silu_mul")?,
            add_rows: f("add_rows")?,
            gather: f("gather")?,
            argmax: f("argmax")?,
            read_only: f("read_only")?,
            to_f16: f("to_f16")?,
            _ctx: ctx,
        })
    }
}

/// The kernels as PTX for `arch`. NVRTC takes seconds over them, so its PTX is kept
/// next to the executable, named by a hash of the source and the arch: the same
/// source is compiled once, and any change to it is compiled again.
fn kernels_ptx(arch: &'static str) -> R<cudarc::nvrtc::Ptx> {
    const SRC: &str = include_str!("kernels.cu");
    // FNV-1a, 64-bit.
    let hash = SRC.bytes().chain(arch.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let path = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join(format!("kernels-{hash:016x}.ptx"))));
    if let Some(text) = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
        return Ok(cudarc::nvrtc::Ptx::from_src(text));
    }
    let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), use_fast_math: Some(true), ..Default::default() };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(SRC, opts).map_err(|e| format!("NVRTC: {e:?}"))?;
    if let Some(p) = &path {
        // Written whole under another name, then renamed: a reader never sees half a file.
        let tmp = p.with_extension(format!("{}.tmp", std::process::id()));
        if std::fs::write(&tmp, ptx.to_src()).is_ok() {
            let _ = std::fs::rename(&tmp, p);
        }
    }
    Ok(ptx)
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
    /// `pad: Some((block, extra))` puts `extra` zero bytes after every `block` bytes.
    fn upload(&mut self, file: &std::fs::File, offset: u64, len: usize, pad: Option<(usize, usize)>) -> R<Buf> {
        let (block, extra) = pad.unwrap_or((STAGE, 0));
        let out_len = len / block * (block + extra) + len % block;
        let mem = unsafe { self.stream.alloc::<u8>(out_len.max(1)) }.map_err(err)?;
        let buf = Buf::new(&self.stream, mem);
        // Whole blocks per staging buffer, so padding never splits one.
        let per = if extra == 0 { STAGE } else { STAGE / (block + extra) * block };
        let mut raw = vec![0u8; if extra == 0 { 0 } else { per }];
        let (mut done, mut out) = (0, 0);
        while done < len {
            let n = per.min(len - done);
            let m = if extra == 0 { n } else { n / block * (block + extra) + n % block };
            let (b, e) = (&mut self.bufs[self.cur], &self.done[self.cur]);
            e.synchronize().map_err(err)?; // this buffer's previous copy has finished
            let host = unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().map_err(err)?, m) };
            if extra == 0 {
                read_at(file, host, offset + done as u64)?;
            } else {
                read_at(file, &mut raw[..n], offset + done as u64)?;
                for (src, dst) in raw[..n].chunks(block).zip(host.chunks_mut(block + extra)) {
                    dst[..src.len()].copy_from_slice(src);
                    dst[src.len()..].fill(0);
                }
            }
            unsafe { cudarc::driver::result::memcpy_htod_async(buf.ptr + out as u64, &*host, self.stream.cu_stream()) }.map_err(err)?;
            e.record(&self.stream).map_err(err)?;
            self.cur ^= 1;
            done += n;
            out += m;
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
    /// This layer's share of the KV page pool: [page * PAGE + offset][kv_dim].
    kcache: Buf,
    vcache: Buf,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Arch {
    Llama,
    Qwen2,
    Phi3,
}

#[derive(Clone, Copy)]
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
    /// KV pages in the pool (`ctx` positions in all, shared by every sequence).
    pages: usize,
    // Activations, MAX_ROWS rows each.
    x: Buf,
    xn: Buf,
    qkv: Buf,
    att: Buf,
    gu: Buf,
    ff: Buf,
    /// x as f16 for the Tensor Cores: MAX_ROWS rows of the widest input.
    xh: Buf,
    // The rows that give logits, MAX_SEQS each.
    xs: Buf,
    logits: Buf,
    best: Buf,
    /// A step's integers: tokens, positions, cache slots, page tables, logit rows.
    ints: Buf,
    pub bos: Option<u32>,
    pub stops: Vec<u32>,
    /// While profiling: GPU time per op of `step`, from events (see `Prof`).
    pub prof: std::cell::RefCell<Option<Prof>>,
}

/// GPU milliseconds per op, summed over the steps run while profiling, and the CPU's
/// own part of each step.
#[derive(Default)]
pub struct Prof {
    pub totals: Vec<(String, f64)>,
    pub steps: usize,
    marks: Vec<(&'static str, cudarc::driver::CudaEvent)>,
    pending: Vec<(&'static str, f64)>,
}

impl Prof {
    fn add(&mut self, name: &str, ms: f64) {
        match self.totals.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 += ms,
            None => self.totals.push((name.to_string(), ms)),
        }
    }
}

/// One token row of a batch: `token` at `pos` of the sequence whose KV pages are `pages`.
pub struct Row<'a> {
    pub token: u32,
    pub pos: usize,
    pub pages: &'a [u32],
    pub logits: bool,
}

/// The free pages of a model's KV pool.
pub struct Pages {
    free: Vec<u32>,
}

impl Pages {
    fn take(&mut self, n: usize) -> Option<Vec<u32>> {
        let at = self.free.len().checked_sub(n)?;
        Some(self.free.split_off(at))
    }
    pub fn give(&mut self, pages: Vec<u32>) {
        self.free.extend(pages);
    }
}

/// A sequence being generated: its tokens (prompt, then answer), how many of them
/// are in the KV cache already, and its pages (reserved for prompt + max_tokens).
pub struct Seq {
    tokens: Vec<u32>,
    prompt: usize,
    fed: usize,
    pub pages: Vec<u32>,
    params: Params,
    rng: u64,
    bytes: Vec<u8>,
    shown: usize,
}

impl Seq {
    pub fn prompt_len(&self) -> usize {
        self.prompt
    }
    pub fn completion(&self) -> usize {
        self.tokens.len() - self.prompt
    }
}

/// What a step gave one sequence.
pub enum Out {
    Text(String),
    Done(&'static str),
}

impl Model {
    /// Loads a GGUF model onto the GPU with a KV pool of `ctx` positions.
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
            // Q6_K is padded to 16-byte blocks (Q6K_BYTES in kernels.cu) for the wide reads.
            let pad = if t.dtype == DType::Q6K { Some((210, Q6K_PAD)) } else { None };
            up.borrow_mut().upload(&file, t.offset, t.bytes as usize, pad)
        };
        let tensor = |name: &str| g.tensors.get(name).ok_or(format!("missing tensor {name}"));
        let mat = |name: &str| -> R<Mat> {
            let t = tensor(name)?;
            let (vals, bytes) = t.dtype.block().ok_or(format!("{name}: type {:?} not supported", t.dtype))?;
            let (cols, rows) = (t.dims[0], t.dims.get(1).copied().unwrap_or(1));
            if cols % 256 != 0 {
                return Err(format!("{name}: {cols} columns is not a multiple of 256"));
            }
            let bytes = if t.dtype == DType::Q6K { bytes + Q6K_PAD as u64 } else { bytes };
            Ok(Mat { buf: raw(t)?, dtype: t.dtype, rows: rows as u32, cols: cols as u32, row_bytes: cols / vals * bytes })
        };
        let vec = |name: &str| -> R<Buf> {
            let t = tensor(name)?;
            if t.dtype != DType::F32 {
                return Err(format!("{name}: expected F32, got {:?}", t.dtype));
            }
            raw(t)
        };
        let (q_dim, kv_dim) = (hp.heads * hp.head_dim, hp.kv_heads * hp.head_dim);
        let pages = ctx.div_ceil(PAGE);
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
                kcache: Buf::zeros(&s, pages * PAGE * kv_dim * 4)?,
                vcache: Buf::zeros(&s, pages * PAGE * kv_dim * 4)?,
            });
        }
        trace("layers", t0);
        let rope_factors = ["rope_freqs.weight", "rope_factors_short.weight"]
            .iter()
            .find(|n| g.tensors.contains_key(**n))
            .map(|n| vec(n))
            .transpose()?;
        let f32s = |n: usize| Buf::zeros(&s, n * 4);
        let special = |k: &str| g.meta.get(&format!("tokenizer.ggml.{k}")).and_then(Value::u).map(|v| v as u32);
        let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").map_or(arch == Arch::Llama, |v| matches!(v, Value::Bool(true)));
        let mut stops: Vec<u32> = ["<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|end|>"]
            .iter()
            .filter_map(|t| tok.id(t))
            .collect();
        stops.extend(special("eos_token_id"));
        let out = g.tensors.contains_key("output.weight").then(|| mat("output.weight")).transpose()?;
        let embd_m = mat("token_embd.weight")?;
        let out_rows = out.as_ref().unwrap_or(&embd_m).rows as usize;
        let m = Model {
            embd: embd_m,
            out,
            out_norm: vec("output_norm.weight")?,
            rope_factors,
            layers,
            pages,
            x: f32s(MAX_ROWS * hp.embd)?,
            xn: f32s(MAX_ROWS * hp.embd)?,
            qkv: f32s(MAX_ROWS * (q_dim + 2 * kv_dim))?,
            att: f32s(MAX_ROWS * q_dim)?,
            gu: f32s(MAX_ROWS * 2 * hp.ffn)?,
            ff: f32s(MAX_ROWS * hp.ffn)?,
            xs: f32s(MAX_SEQS * hp.embd)?,
            xh: Buf::zeros(&s, MAX_ROWS * hp.embd.max(hp.ffn).max(q_dim) * 2)?,
            logits: f32s(MAX_SEQS * out_rows)?,
            best: Buf::zeros(&s, MAX_SEQS * 4)?,
            ints: Buf::zeros(&s, (3 * MAX_ROWS + MAX_ROWS * pages + MAX_SEQS) * 4)?,
            bos: if add_bos { special("bos_token_id") } else { None },
            prof: Default::default(),
            stops,
            hp,
            tok,
            gpu,
        };
        m.gpu.stream.synchronize().map_err(err)?;
        trace("weights uploaded", t0);
        Ok(m)
    }

    fn out_mat(&self) -> &Mat {
        self.out.as_ref().unwrap_or(&self.embd)
    }

    /// Y[c] (+)= W . X[c] for n rows of X (ldx floats apart) into rows of Y (ldy apart).
    fn matmul(&self, w: &Mat, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, acc: bool) -> R<()> {
        // One token: K-quants with wide reads, other types 4 rows a warp when that still
        // gives the GPU enough blocks. Batches: 2 rows by 8 columns a warp.
        let [mm8, mv4, mv1, tc, tcs] = &self.gpu.matmul[&w.dtype];
        let wide = self.gpu.wide.get(&w.dtype);
        let (f, rows_per_block, cols_per_block, block) = match (n, wide) {
            (1, Some(mw)) => (mw, 8, 1, (32, 8)),
            (1, None) if w.rows >= 4096 => (mv4, 32, 1, (32, 8)),
            (1, None) => (mv1, 8, 1, (32, 8)),
            (2..=TC_FROM_MINUS_1, _) => (mm8, 16, 8, (32, 8)),
            (TC_FROM..=63, _) => (tcs, 64, 32, (256, 1)),
            _ => (tc, 64, 128, (256, 1)),
        };
        if std::ptr::eq(f, tc) || std::ptr::eq(f, tcs) {
            // x as f16 first, then the Tensor Cores.
            let len = (n * ldx) as i64;
            launch!(self.gpu.stream, &self.gpu.to_f16, cfg(((len as u64).div_ceil(1024) as u32, 1), (256, 1), 0), (
                x_ = x, o = self.xh.ptr, l = len,
            ))?;
            let grid = (w.rows.div_ceil(rows_per_block), (n as u32).div_ceil(cols_per_block));
            return launch!(self.gpu.stream, f, cfg(grid, block, tc_smem(cols_per_block as usize) as u32), (
                w_ = w.buf.ptr, x_ = self.xh.ptr, y_ = y, rows = w.rows as i32, cols = w.cols as i32,
                rb = w.row_bytes as i64, n_ = n as i32, lx = ldx as i32, ly = ldy as i32, a = acc as i32,
            ));
        }
        let grid = (w.rows.div_ceil(rows_per_block), (n as u32).div_ceil(cols_per_block));
        launch!(self.gpu.stream, f, cfg(grid, block, 0), (
            w_ = w.buf.ptr, x_ = x, y_ = y, rows = w.rows as i32, cols = w.cols as i32,
            rb = w.row_bytes as i64, n_ = n as i32, lx = ldx as i32, ly = ldy as i32, a = acc as i32,
        ))
    }

    fn rmsnorm(&self, x: u64, w: u64, out: u64, n: usize) -> R<()> {
        launch!(self.gpu.stream, &self.gpu.rmsnorm, cfg((n as u32, 1), (1024, 1), 0), (
            x_ = x, w_ = w, o = out, len = self.hp.embd as i32, eps = self.hp.eps,
        ))
    }

    fn add_rows(&self, x: u64, b: u64, len: usize, ld: usize, n: usize) -> R<()> {
        launch!(self.gpu.stream, &self.gpu.add_rows, cfg(((len as u32).div_ceil(256), n as u32), (256, 1), 0), (
            x_ = x, b_ = b, l = len as i32, ld_ = ld as i32,
        ))
    }

    fn rope(&self, v: u64, heads: usize, ld: usize, pos: u64, n: usize) -> R<()> {
        let hp = &self.hp;
        let pairs = (heads * hp.rot_dim / 2) as u32;
        launch!(self.gpu.stream, &self.gpu.rope, cfg((pairs.div_ceil(128), n as u32), (128, 1), 0), (
            v_ = v, h = heads as i32, hd = hp.head_dim as i32, rd = hp.rot_dim as i32, p = pos, ld_ = ld as i32,
            th = hp.theta, fac = self.rope_factors.as_ref().map_or(0u64, |b| b.ptr), nx = hp.neox as i32, ms = 1.0f32,
        ))
    }

    /// Profiling: an event after the op named `name` (its GPU time is from the event before).
    fn mark(&self, name: &'static str, _t: &mut std::time::Instant) -> R<()> {
        if let Some(p) = self.prof.borrow_mut().as_mut() {
            let e = self.gpu.stream.context().new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err)?;
            e.record(&self.gpu.stream).map_err(err)?;
            p.marks.push((name, e));
        }
        Ok(())
    }

    /// Starts or stops profiling; the profile so far.
    pub fn profile(&self, on: bool) -> Option<Prof> {
        std::mem::replace(&mut *self.prof.borrow_mut(), on.then(Prof::default))
    }

    /// Runs a batch of rows through the model: the K/V of every row go into its
    /// sequence's pages, and each row attends to its own sequence up to its position.
    /// Rows of one sequence come in position order. Logits of the rows marked
    /// `logits` land in `self.logits`, one row each, in order; returns how many.
    pub fn step(&self, rows: &[Row]) -> R<usize> {
        let hp = &self.hp;
        let n = rows.len();
        if n == 0 || n > MAX_ROWS {
            return Err(format!("a step takes 1..={MAX_ROWS} rows, not {n}"));
        }
        let mut t = std::time::Instant::now();
        let cpu_start = std::time::Instant::now();
        if let Some(p) = self.prof.borrow_mut().as_mut() {
            p.marks.clear();
            let e = self.gpu.stream.context().new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err)?;
            e.record(&self.gpu.stream).map_err(err)?;
            p.marks.push(("start", e));
        }
        let maxp = self.pages;
        let mut ints = vec![0i32; 3 * n + n * maxp + MAX_SEQS];
        let (mut picks, mut longest) = (0, 0);
        for (i, r) in rows.iter().enumerate() {
            if r.pos >= hp.ctx {
                return Err(format!("context full ({} positions)", hp.ctx));
            }
            if r.token >= self.embd.rows || r.pages.len() > maxp {
                return Err(format!("bad row: token {}, {} pages", r.token, r.pages.len()));
            }
            let page = *r.pages.get(r.pos / PAGE).ok_or(format!("position {} has no KV page", r.pos))?;
            ints[i] = r.token as i32;
            ints[n + i] = r.pos as i32;
            ints[2 * n + i] = (page as usize * PAGE + r.pos % PAGE) as i32;
            for (j, &p) in r.pages.iter().enumerate() {
                ints[3 * n + i * maxp + j] = p as i32;
            }
            if r.logits {
                if picks == MAX_SEQS {
                    return Err(format!("more than {MAX_SEQS} logit rows in a step"));
                }
                ints[3 * n + n * maxp + picks] = i as i32;
                picks += 1;
            }
            longest = longest.max(r.pos + 1);
        }
        let s = &self.gpu.stream;
        // The raw copy below does not bind the context the way a launch does, and the
        // worker steps on its own engine thread.
        s.context().bind_to_thread().map_err(err)?;
        unsafe { cudarc::driver::result::memcpy_htod_async(self.ints.ptr, &ints, s.cu_stream()) }.map_err(err)?;
        let at = |k: usize| self.ints.ptr + 4 * k as u64;
        let (tok, pos, slot, table, pick) = (at(0), at(n), at(2 * n), at(3 * n), at(3 * n + n * maxp));
        let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1e3;
        self.mark("copy: step's integers to VRAM", &mut t)?;

        let (q_dim, kv_dim) = (hp.heads * hp.head_dim, hp.kv_heads * hp.head_dim);
        let qkv_dim = q_dim + 2 * kv_dim;
        let (q, k, v) = (self.qkv.ptr, self.qkv.ptr + 4 * q_dim as u64, self.qkv.ptr + 4 * (q_dim + kv_dim) as u64);
        let e = &self.embd;
        launch!(s, &self.gpu.getrow[&e.dtype], cfg((e.cols.div_ceil(256), n as u32), (256, 1), 0), (
            w = e.buf.ptr, o = self.x.ptr, t_ = tok, c = e.cols as i32, rb = e.row_bytes as i64,
        ))?;
        self.mark("embedding", &mut t)?;
        for l in &self.layers {
            self.rmsnorm(self.x.ptr, l.attn_norm.ptr, self.xn.ptr, n)?;
            self.mark("rmsnorm", &mut t)?;
            match l.qkv.as_slice() {
                [fused] => self.matmul(fused, self.xn.ptr, hp.embd, q, qkv_dim, n, false)?,
                [wq, wk, wv] => {
                    self.matmul(wq, self.xn.ptr, hp.embd, q, qkv_dim, n, false)?;
                    self.matmul(wk, self.xn.ptr, hp.embd, k, qkv_dim, n, false)?;
                    self.matmul(wv, self.xn.ptr, hp.embd, v, qkv_dim, n, false)?;
                }
                _ => unreachable!(),
            }
            self.mark("qkv", &mut t)?;
            if let [bq, bk, bv] = l.bias.as_slice() {
                self.add_rows(q, bq.ptr, q_dim, qkv_dim, n)?;
                self.add_rows(k, bk.ptr, kv_dim, qkv_dim, n)?;
                self.add_rows(v, bv.ptr, kv_dim, qkv_dim, n)?;
            }
            self.rope(q, hp.heads, qkv_dim, pos, n)?;
            self.rope(k, hp.kv_heads, qkv_dim, pos, n)?;
            self.mark("bias + rope", &mut t)?;
            launch!(s, &self.gpu.kv_store, cfg(((kv_dim as u32).div_ceil(256), n as u32), (256, 1), 0), (
                k_ = k, v_ = v, kc = l.kcache.ptr, vc = l.vcache.ptr, sl = slot, kvd = kv_dim as i32, ld = qkv_dim as i32,
            ))?;
            launch!(s, &self.gpu.attention, cfg((hp.heads as u32, n as u32), (128, 1), (longest * 4) as u32), (
                q_ = q, kc = l.kcache.ptr, vc = l.vcache.ptr, o = self.att.ptr, h = hp.heads as i32,
                kvh = hp.kv_heads as i32, hd = hp.head_dim as i32, p = pos, tb = table, mp = maxp as i32,
                ldq = qkv_dim as i32, sc = 1.0 / (hp.head_dim as f32).sqrt(),
            ))?;
            self.mark("kv store + attention", &mut t)?;
            self.matmul(&l.wo, self.att.ptr, q_dim, self.x.ptr, hp.embd, n, true)?;
            self.mark("wo", &mut t)?;
            self.rmsnorm(self.x.ptr, l.ffn_norm.ptr, self.xn.ptr, n)?;
            self.mark("rmsnorm", &mut t)?;
            let up = self.gu.ptr + 4 * hp.ffn as u64;
            match l.gate_up.as_slice() {
                [fused] => self.matmul(fused, self.xn.ptr, hp.embd, self.gu.ptr, 2 * hp.ffn, n, false)?,
                [gate, upm] => {
                    self.matmul(gate, self.xn.ptr, hp.embd, self.gu.ptr, 2 * hp.ffn, n, false)?;
                    self.matmul(upm, self.xn.ptr, hp.embd, up, 2 * hp.ffn, n, false)?;
                }
                _ => unreachable!(),
            }
            self.mark("gate + up", &mut t)?;
            launch!(s, &self.gpu.silu_mul, cfg(((hp.ffn as u32).div_ceil(256), n as u32), (256, 1), 0), (
                g = self.gu.ptr, u = up, o = self.ff.ptr, len = hp.ffn as i32, ld = 2 * hp.ffn as i32,
            ))?;
            self.mark("silu", &mut t)?;
            self.matmul(&l.down, self.ff.ptr, hp.ffn, self.x.ptr, hp.embd, n, true)?;
            self.mark("down", &mut t)?;
            // Windows (WDDM) holds launches back in a buffer; asking about the stream
            // hands the layer's launches to the GPU now instead of at the final wait.
            unsafe { cudarc::driver::sys::cuStreamQuery(s.cu_stream()) };
        }
        if picks > 0 {
            launch!(s, &self.gpu.gather, cfg(((hp.embd as u32).div_ceil(256), picks as u32), (256, 1), 0), (
                x_ = self.x.ptr, o = self.xs.ptr, idx = pick, len = hp.embd as i32,
            ))?;
            self.rmsnorm(self.xs.ptr, self.out_norm.ptr, self.xs.ptr, picks)?;
            let out = self.out_mat();
            self.matmul(out, self.xs.ptr, hp.embd, self.logits.ptr, out.rows as usize, picks, false)?;
            self.mark("logits", &mut t)?;
        }
        if let Some(p) = self.prof.borrow_mut().as_mut() {
            self.gpu.stream.synchronize().map_err(err)?;
            p.add(&format!("cpu: building the step"), cpu_ms);
            for w in p.marks.windows(2) {
                let ms = w[0].1.elapsed_ms(&w[1].1).map_err(err)? as f64;
                let name = w[1].0;
                p.pending.push((name, ms));
            }
            for (name, ms) in std::mem::take(&mut p.pending) {
                p.add(name, ms);
            }
            p.steps += 1;
        }
        Ok(picks)
    }

    /// The most likely next token of each of the first `n` logit rows.
    fn argmax(&self, n: usize) -> R<Vec<u32>> {
        let s = &self.gpu.stream;
        let ld = self.out_mat().rows as usize;
        launch!(s, &self.gpu.argmax, cfg((n as u32, 1), (1024, 1), 0), (
            x = self.logits.ptr, len = self.hp.vocab.min(ld) as i32, ld_ = ld as i32, o = self.best.ptr,
        ))?;
        let mut out = vec![0i32; n];
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut out, self.best.ptr, s.cu_stream()).map_err(err)? };
        s.synchronize().map_err(err)?;
        Ok(out.into_iter().map(|t| t as u32).collect())
    }

    fn logits_row(&self, i: usize) -> R<Vec<f32>> {
        let s = &self.gpu.stream;
        let ld = self.out_mat().rows as usize;
        let mut logits = vec![0f32; self.hp.vocab.min(ld)];
        let src = self.logits.ptr + (4 * i * ld) as u64;
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut logits, src, s.cu_stream()).map_err(err)? };
        s.synchronize().map_err(err)?;
        Ok(logits)
    }

    /// Every page of the KV pool, free.
    pub fn pages(&self) -> Pages {
        Pages { free: (0..self.pages as u32).rev().collect() }
    }

    /// A new sequence for `prompt` with its pages taken from `pages`: None while too
    /// few are free, an error when it could never fit.
    pub fn seq(&self, prompt: Vec<u32>, params: Params, pages: &mut Pages) -> R<Option<Seq>> {
        if prompt.is_empty() || prompt.len() >= self.hp.ctx {
            return Err(format!("prompt of {} tokens does not fit the context of {}", prompt.len(), self.hp.ctx));
        }
        let need = (prompt.len() + params.max_tokens.max(1)).min(self.hp.ctx).div_ceil(PAGE);
        let Some(got) = pages.take(need) else { return Ok(None) };
        Ok(Some(Seq {
            prompt: prompt.len(),
            tokens: prompt,
            fed: 0,
            pages: got,
            rng: params.seed.max(1),
            params,
            bytes: Vec::new(),
            shown: 0,
        }))
    }

    /// One forward pass for all of `seqs`: the next token of every sequence that is
    /// answering, then prompt chunks while rows are left. Returns what each one got.
    pub fn step_seqs(&self, seqs: &mut [Seq]) -> R<Vec<(usize, Out)>> {
        // (sequence, rows fed now); answering sequences first, so a long prompt never stalls them.
        let mut plan: Vec<(usize, usize)> = Vec::new();
        let mut budget = MAX_ROWS;
        for answering in [true, false] {
            for (i, s) in seqs.iter().enumerate() {
                let left = s.tokens.len() - s.fed;
                if left == 0 || (left == 1) != answering || budget == 0 {
                    continue;
                }
                let k = left.min(budget);
                plan.push((i, k));
                budget -= k;
            }
        }
        let mut rows = Vec::with_capacity(MAX_ROWS - budget);
        let mut owners = Vec::new();
        for &(i, k) in &plan {
            let s = &seqs[i];
            for pos in s.fed..s.fed + k {
                rows.push(Row { token: s.tokens[pos], pos, pages: &s.pages, logits: pos + 1 == s.tokens.len() });
            }
            if s.fed + k == s.tokens.len() {
                owners.push(i);
            }
        }
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let picks = self.step(&rows)?;
        drop(rows);
        for &(i, k) in &plan {
            seqs[i].fed += k;
        }
        let best = if picks > 0 { self.argmax(picks)? } else { Vec::new() };
        let mut events = Vec::new();
        for (j, &i) in owners.iter().enumerate() {
            let s = &mut seqs[i];
            let next = match s.params.temperature > 0.0 {
                true => sample(&self.logits_row(j)?, &s.params, &mut s.rng),
                false => best[j],
            };
            if self.stops.contains(&next) {
                events.push((i, Out::Done("stop")));
                continue;
            }
            s.tokens.push(next);
            s.bytes.extend(self.tok.bytes(next));
            let valid = match std::str::from_utf8(&s.bytes[s.shown..]) {
                Ok(t) => t.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid > 0 {
                let piece = std::str::from_utf8(&s.bytes[s.shown..s.shown + valid]).unwrap_or("");
                events.push((i, Out::Text(piece.to_string())));
                s.shown += valid;
            }
            if s.completion() >= s.params.max_tokens || s.tokens.len() >= self.hp.ctx {
                events.push((i, Out::Done("length")));
            }
        }
        Ok(events)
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

    /// Generates after `prompt` alone, handing text pieces to `emit` (which returns
    /// false to stop). Returns (completion tokens, finish reason).
    pub fn generate(&self, prompt: &[u32], p: &Params, mut emit: impl FnMut(&str) -> bool) -> R<(usize, &'static str)> {
        let mut pages = self.pages();
        let mut s = self.seq(prompt.to_vec(), *p, &mut pages)?.ok_or("the KV pool is too small for this prompt")?;
        loop {
            for (_, out) in self.step_seqs(std::slice::from_mut(&mut s))? {
                match out {
                    Out::Text(t) if !emit(&t) => return Ok((s.completion(), "stop")),
                    Out::Text(_) => {}
                    Out::Done(finish) => return Ok((s.completion(), finish)),
                }
            }
        }
    }

    /// Tokens of a prompt, with BOS when the model wants one.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut t: Vec<u32> = self.bos.into_iter().collect();
        t.extend(self.tok.encode(text));
        t
    }
}

/// Top-64, temperature and top-p sampling from one row of logits.
fn sample(logits: &[f32], p: &Params, rng: &mut u64) -> u32 {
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
            return idx[i];
        }
        x -= w[i];
    }
    idx[keep.saturating_sub(1)]
}

/// Load-phase timings on stderr when VI0OS_TRACE is set.
fn trace(what: &str, t0: std::time::Instant) {
    if std::env::var_os("VI0OS_TRACE").is_some() {
        eprintln!("[trace] {what}: {:.3}s", t0.elapsed().as_secs_f64());
    }
}

/// Whether this engine can run the file: a few words about the model, or why not.
pub fn probe(path: &Path) -> R<String> {
    let cut_short = "the file ends too early; it looks like a copy or download that did not finish";
    let g = Gguf::open(path).map_err(|e| match e {
        e if e.contains("failed to fill whole buffer") => cut_short.to_string(),
        e if e.contains("not a GGUF file") => "it is not a GGUF file, whatever its name says".to_string(),
        e => e,
    })?;
    let size = std::fs::metadata(path).map_err(err)?.len();
    if g.tensors.values().any(|t| t.offset + t.bytes > size) {
        return Err(cut_short.into());
    }
    if !matches!(g.arch(), "llama" | "qwen2" | "phi3") {
        return Err(format!("its architecture is {:?}, and VO runs llama, qwen2 and phi3 models", g.arch()));
    }
    let layers = g.num("block_count").ok_or("it does not say how many layers it has")? as usize;
    for (name, t) in &g.tensors {
        if !name.ends_with(".weight") || t.dims.len() != 2 {
            continue;
        }
        if t.dtype.block().is_none() {
            return Err(format!(
                "{name} is stored as {:?}, which VO does not read yet (Q4_K, Q5_K, Q6_K, Q8_0, F16 and F32 work, so Q4_K_M, Q5_K_M, Q6_K and Q8_0 files do)",
                t.dtype
            ));
        }
        if t.dims[0] % 256 != 0 {
            return Err(format!("the model is {} wide in {name}, and VO's kernels need widths that are multiples of 256 (very small models are not)", t.dims[0]));
        }
    }
    Tokenizer::from_gguf(&g)?;
    Ok(format!("{}, {layers} layers", g.arch()))
}
