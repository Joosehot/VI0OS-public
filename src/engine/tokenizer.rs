//! Tokenizers read from GGUF: byte-level BPE ("gpt2": Llama 3, Qwen2) and
//! SentencePiece BPE ("llama": Phi-3). Control tokens are matched as whole strings.
use crate::gguf::{Gguf, Value};
use std::collections::HashMap;

pub struct Tokenizer {
    kind: Kind,
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    scores: Vec<f32>,
    /// Control tokens, longest first.
    specials: Vec<(String, u32)>,
    pre: Option<fancy_regex::Regex>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
}

#[derive(PartialEq)]
enum Kind {
    Bpe,
    Spm,
}

const LLAMA3_PRE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_PRE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2_PRE: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let get = |k: &str| g.meta.get(&format!("tokenizer.ggml.{k}"));
        let model = get("model").and_then(Value::s).unwrap_or("");
        let kind = match model {
            "gpt2" => Kind::Bpe,
            "llama" => Kind::Spm,
            m => return Err(format!("tokenizer model {m:?} not supported")),
        };
        let tokens: Vec<String> = get("tokens")
            .and_then(Value::arr)
            .ok_or("no tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.s().unwrap_or("").to_string())
            .collect();
        let types: Vec<u64> = get("token_type").and_then(Value::arr).map_or(vec![], |a| a.iter().map(|v| v.u().unwrap_or(1)).collect());
        let scores: Vec<f32> = get("scores").and_then(Value::arr).map_or(vec![], |a| a.iter().map(|v| v.f().unwrap_or(0.0) as f32).collect());
        let mut merges = HashMap::new();
        for (rank, m) in get("merges").and_then(Value::arr).unwrap_or(&[]).iter().enumerate() {
            if let Some((a, b)) = m.s().and_then(|s| s.split_once(' ')) {
                merges.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }
        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        // 3 = control, 4 = user-defined: matched as whole strings, never split.
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, &t)| t == 3 || t == 4)
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .filter(|(s, _)| !s.is_empty())
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let pre = match (kind == Kind::Bpe, get("pre").and_then(Value::s).unwrap_or("")) {
            (false, _) => None,
            (true, "llama-bpe" | "llama3") => Some(LLAMA3_PRE),
            (true, "qwen2") => Some(QWEN2_PRE),
            (true, _) => Some(GPT2_PRE),
        }
        .map(|p| fancy_regex::Regex::new(p).map_err(|e| e.to_string()))
        .transpose()?;
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer { kind, tokens, ids, merges, scores, specials, pre, byte_enc, byte_dec })
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    pub fn vocab(&self) -> usize {
        self.tokens.len()
    }

    /// Encodes text; control-token strings inside it become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let next = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                .min_by_key(|&(p, len, _)| (p, usize::MAX - len));
            match next {
                Some((p, len, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            Kind::Bpe => {
                let pre = self.pre.as_ref().expect("bpe has a pre-tokenizer");
                for m in pre.find_iter(text).flatten() {
                    let word: String = m.as_str().bytes().map(|b| self.byte_enc[b as usize]).collect();
                    self.bpe(&word, out);
                }
            }
            Kind::Spm => {
                let word = format!("▁{}", text.replace(' ', "▁"));
                self.spm(&word, out);
            }
        }
    }

    /// Byte-level BPE: merge the lowest-ranked adjacent pair until none is left.
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<String> = word.chars().map(String::from).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| self.merges.get(&(parts[i].clone(), parts[i + 1].clone())).map(|&r| (r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        for p in parts {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                None => out.extend(p.chars().filter_map(|c| self.ids.get(&c.to_string()).copied())),
            }
        }
    }

    /// SentencePiece BPE: merge the adjacent pair whose merged piece scores highest.
    fn spm(&self, word: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<String> = word.chars().map(String::from).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| {
                    let id = *self.ids.get(&format!("{}{}", parts[i], parts[i + 1]))?;
                    Some((self.scores.get(id as usize).copied().unwrap_or(0.0), i))
                })
                .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        for p in parts {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                None => {
                    for b in p.bytes() {
                        if let Some(&id) = self.ids.get(&format!("<0x{b:02X}>")) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// The bytes a token stands for (may be part of a UTF-8 character).
    pub fn bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return vec![] };
        if self.specials.iter().any(|(_, s)| *s == id) {
            return vec![];
        }
        match self.kind {
            Kind::Bpe => t.chars().filter_map(|c| self.byte_dec.get(&c).copied()).collect(),
            Kind::Spm => {
                if t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                    return u8::from_str_radix(&t[3..5], 16).map(|b| vec![b]).unwrap_or_default();
                }
                t.replace('▁', " ").into_bytes()
            }
        }
    }
}

/// GPT-2's reversible map from bytes to printable characters.
fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap_or('?')
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap_or('?')
        };
    }
    map
}
