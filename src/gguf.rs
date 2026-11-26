//! GGUF reader: metadata, tensor table, and the VRAM footprint estimate the
//! scheduler uses before a model's first load.
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    S(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn u(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn f(&self) -> Option<f64> {
        match self {
            Value::F(v) => Some(*v),
            Value::U(v) => Some(*v as f64),
            Value::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn s(&self) -> Option<&str> {
        match self {
            Value::S(s) => Some(s),
            _ => None,
        }
    }
    pub fn arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// GGML tensor types this engine knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Other(u32),
}

impl DType {
    fn from(t: u32) -> DType {
        match t {
            0 => DType::F32,
            1 => DType::F16,
            8 => DType::Q8_0,
            12 => DType::Q4K,
            13 => DType::Q5K,
            14 => DType::Q6K,
            t => DType::Other(t),
        }
    }
    /// (values per block, bytes per block)
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            DType::F32 => (1, 4),
            DType::F16 => (1, 2),
            DType::Q8_0 => (32, 34),
            DType::Q4K => (256, 144),
            DType::Q5K => (256, 176),
            DType::Q6K => (256, 210),
            DType::Other(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<u64>,
    pub dtype: DType,
    /// Absolute offset in the file.
    pub offset: u64,
    pub bytes: u64,
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"GGUF" {
            return Err(format!("{}: not a GGUF file", path.display()));
        }
        let _version = u32_(&mut r)?;
        let n_tensors = u64_(&mut r)?;
        let n_kv = u64_(&mut r)?;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let key = string(&mut r)?;
            let ty = u32_(&mut r)?;
            meta.insert(key, value(&mut r, ty)?);
        }
        let mut infos = Vec::new();
        for _ in 0..n_tensors {
            let name = string(&mut r)?;
            let n = u32_(&mut r)?;
            let dims = (0..n).map(|_| u64_(&mut r)).collect::<Result<Vec<_>, _>>()?;
            let dtype = DType::from(u32_(&mut r)?);
            let offset = u64_(&mut r)?;
            infos.push((name, dims, dtype, offset));
        }
        let align = meta.get("general.alignment").and_then(Value::u).unwrap_or(32);
        let pos = r.stream_position().map_err(|e| e.to_string())?;
        let data = pos.div_ceil(align) * align;
        let mut tensors = HashMap::new();
        for (name, dims, dtype, offset) in infos {
            let elems: u64 = dims.iter().product();
            let bytes = dtype.block().map_or(0, |(vals, b)| elems / vals * b);
            tensors.insert(name, Tensor { dims, dtype, offset: data + offset, bytes });
        }
        Ok(Gguf { meta, tensors })
    }

    pub fn arch(&self) -> &str {
        self.meta.get("general.architecture").and_then(Value::s).unwrap_or("?")
    }

    /// `{arch}.{key}` as a number.
    pub fn num(&self, key: &str) -> Option<f64> {
        self.meta.get(&format!("{}.{key}", self.arch())).and_then(Value::f)
    }
}

const CUDA_CONTEXT: u64 = 300 << 20;
// Activations of a full step (MAX_ROWS token rows) for models up to 8B.
const COMPUTE: u64 = 160 << 20;

/// Weights + f32 KV cache for `ctx_total` tokens + logits/activations + CUDA context.
pub fn footprint(path: &Path, file_bytes: u64, ctx_total: u64) -> Result<u64, String> {
    let g = Gguf::open(path)?;
    let layers = g.num("block_count").unwrap_or(32.0) as u64;
    let embd = g.num("embedding_length").unwrap_or(4096.0) as u64;
    let heads = (g.num("attention.head_count").unwrap_or(32.0) as u64).max(1);
    let heads_kv = g.num("attention.head_count_kv").map_or(heads, |v| v as u64);
    let head_dim = embd / heads;
    let vocab = g.meta.get("tokenizer.ggml.tokens").and_then(Value::arr).map_or(32000, |a| a.len() as u64);
    let kv = layers * ctx_total * heads_kv * head_dim * 2 * 4;
    Ok(file_bytes + kv + vocab * 4 * crate::engine::MAX_SEQS as u64 + COMPUTE + CUDA_CONTEXT)
}

fn value(r: &mut impl Read, ty: u32) -> Result<Value, String> {
    Ok(match ty {
        0 => Value::U(bytes::<1>(r)?[0] as u64),
        1 => Value::I(bytes::<1>(r)?[0] as i8 as i64),
        2 => Value::U(u16::from_le_bytes(bytes(r)?) as u64),
        3 => Value::I(i16::from_le_bytes(bytes(r)?) as i64),
        4 => Value::U(u32_(r)? as u64),
        5 => Value::I(u32_(r)? as i32 as i64),
        6 => Value::F(f32::from_le_bytes(bytes(r)?) as f64),
        7 => Value::Bool(bytes::<1>(r)?[0] != 0),
        8 => Value::S(string(r)?),
        9 => {
            let inner = u32_(r)?;
            let n = u64_(r)?;
            let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
            for _ in 0..n {
                v.push(value(r, inner)?);
            }
            Value::Arr(v)
        }
        10 => Value::U(u64_(r)?),
        11 => Value::I(u64_(r)? as i64),
        12 => Value::F(f64::from_le_bytes(bytes(r)?)),
        t => return Err(format!("unknown GGUF value type {t}")),
    })
}

fn bytes<const N: usize>(r: &mut impl Read) -> Result<[u8; N], String> {
    let mut b = [0u8; N];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}
fn u32_(r: &mut impl Read) -> Result<u32, String> { Ok(u32::from_le_bytes(bytes(r)?)) }
fn u64_(r: &mut impl Read) -> Result<u64, String> { Ok(u64::from_le_bytes(bytes(r)?)) }
fn string(r: &mut impl Read) -> Result<String, String> {
    let n = u64_(r)?;
    if n > 1 << 24 {
        return Err("GGUF string too long".into());
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}
