#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    pub pos: usize,
    pub msg: String,
}

pub const MAX_DEPTH: usize = 128;

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    depth: usize,
}

pub fn parse(text: &str) -> Result<Json, JsonError> {
    let mut p = Parser { s: text.as_bytes(), pos: 0, depth: 0 };
    let v = p.value()?;
    p.ws();
    if p.pos < p.s.len() {
        return p.err("trailing characters");
    }
    Ok(v)
}

impl<'a> Parser<'a> {
    fn err<T>(&self, msg: &str) -> Result<T, JsonError> {
        Err(JsonError { pos: self.pos, msg: msg.to_string() })
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }
    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.pos += 1;
        }
    }
    fn lit(&mut self, word: &str, v: Json) -> Result<Json, JsonError> {
        if self.s[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(v)
        } else {
            self.err("invalid literal")
        }
    }
    fn value(&mut self) -> Result<Json, JsonError> {
        self.ws();
        match self.peek() {
            None => self.err("unexpected end"),
            Some(b'n') => self.lit("null", Json::Null),
            Some(b't') => self.lit("true", Json::Bool(true)),
            Some(b'f') => self.lit("false", Json::Bool(false)),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'[') | Some(b'{') => self.nested(),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => self.err("unexpected character"),
        }
    }
    fn nested(&mut self) -> Result<Json, JsonError> {
        let is_arr = self.peek() == Some(b'[');
        let close = if is_arr { b']' } else { b'}' };
        if self.depth >= MAX_DEPTH {
            return self.err("too deep");
        }
        self.depth += 1;
        self.pos += 1;
        let mut arr = Vec::new();
        let mut obj = Vec::new();
        self.ws();
        if self.peek() == Some(close) {
            self.pos += 1;
        } else {
            loop {
                if is_arr {
                    arr.push(self.value()?);
                } else {
                    self.ws();
                    if self.peek() != Some(b'"') {
                        return self.err("expected key");
                    }
                    let k = self.string()?;
                    self.ws();
                    if self.peek() != Some(b':') {
                        return self.err("expected ':'");
                    }
                    self.pos += 1;
                    obj.push((k, self.value()?));
                }
                self.ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(c) if c == close => {
                        self.pos += 1;
                        break;
                    }
                    None => return self.err("unexpected end"),
                    _ => return self.err("expected ',' or close"),
                }
            }
        }
        self.depth -= 1;
        Ok(if is_arr { Json::Arr(arr) } else { Json::Obj(obj) })
    }
    fn digits(&mut self) -> usize {
        let st = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        self.pos - st
    }
    fn number(&mut self) -> Result<Json, JsonError> {
        let st = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        if self.peek() == Some(b'0') {
            self.pos += 1;
        } else if self.digits() == 0 {
            return self.err("invalid number");
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if self.digits() == 0 {
                return self.err("invalid fraction");
            }
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.pos += 1;
            if let Some(b'+' | b'-') = self.peek() {
                self.pos += 1;
            }
            if self.digits() == 0 {
                return self.err("invalid exponent");
            }
        }
        let t = core::str::from_utf8(&self.s[st..self.pos]).unwrap_or("");
        match t.parse::<f64>() {
            Ok(x) => Ok(Json::Num(x)),
            Err(_) => Err(JsonError { pos: st, msg: "invalid number".to_string() }),
        }
    }
    fn hex4(&mut self) -> Result<u32, JsonError> {
        let mut v = 0u32;
        for _ in 0..4 {
            let d = match self.peek().and_then(|c| (c as char).to_digit(16)) {
                Some(d) => d,
                None => return self.err("invalid \\u escape"),
            };
            v = v * 16 + d;
            self.pos += 1;
        }
        Ok(v)
    }
    fn string(&mut self) -> Result<String, JsonError> {
        self.pos += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = match self.peek() {
                None => return self.err("unterminated string"),
                Some(c) => c,
            };
            if c < 0x20 {
                return self.err("control character in string");
            }
            self.pos += 1;
            if c == b'"' {
                break;
            }
            if c != b'\\' {
                out.push(c);
                continue;
            }
            let e = match self.peek() {
                None => return self.err("unterminated string"),
                Some(e) => e,
            };
            self.pos += 1;
            let ch = match e {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    let at = self.pos - 2;
                    let mut u = self.hex4()?;
                    if (0xDC00..0xE000).contains(&u) {
                        return Err(JsonError { pos: at, msg: "lone surrogate".to_string() });
                    }
                    if (0xD800..0xDC00).contains(&u) {
                        if !self.s[self.pos..].starts_with(b"\\u") {
                            return Err(JsonError { pos: at, msg: "lone surrogate".to_string() });
                        }
                        self.pos += 2;
                        let lo = self.hex4()?;
                        if !(0xDC00..0xE000).contains(&lo) {
                            return Err(JsonError { pos: at, msg: "lone surrogate".to_string() });
                        }
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    match char::from_u32(u) {
                        Some(ch) => ch,
                        None => return self.err("invalid code point"),
                    }
                }
                _ => {
                    self.pos -= 1;
                    return self.err("invalid escape");
                }
            };
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
        String::from_utf8(out).or_else(|_| self.err("invalid utf-8"))
    }
}

static NULL: Json = Json::Null;

fn whole(x: f64) -> bool {
    x.is_finite() && (x as i64) as f64 == x
}

fn esc(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write(v: &Json, out: &mut String) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Num(x) => {
            let x = *x;
            if !x.is_finite() {
                out.push_str("null")
            } else if whole(x) && x < 1e15 && x > -1e15 {
                out.push_str(&format!("{}", x as i64))
            } else {
                out.push_str(&format!("{}", x))
            }
        }
        Json::Str(s) => esc(s, out),
        Json::Arr(a) => {
            out.push('[');
            for (i, e) in a.iter().enumerate() {
                if i > 0 { out.push(','); }
                write(e, out);
            }
            out.push(']');
        }
        Json::Obj(o) => {
            out.push('{');
            for (i, (k, e)) in o.iter().enumerate() {
                if i > 0 { out.push(','); }
                esc(k, out);
                out.push(':');
                write(e, out);
            }
            out.push('}');
        }
    }
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_object()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn at(&self, index: usize) -> Option<&Json> {
        self.as_array()?.get(index)
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let Json::Num(x) = self { Some(*x) } else { None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        let x = self.as_f64()?;
        if whole(x) && x >= 0.0 && x <= 9007199254740992.0 { Some(x as u64) } else { None }
    }
    pub fn as_i64(&self) -> Option<i64> {
        let x = self.as_f64()?;
        if whole(x) && x >= -9007199254740992.0 && x <= 9007199254740992.0 { Some(x as i64) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_array(&self) -> Option<&[Json]> {
        if let Json::Arr(a) = self { Some(a) } else { None }
    }
    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        if let Json::Obj(o) = self { Some(o) } else { None }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }
    pub fn set(&mut self, key: &str, value: Json) {
        if !matches!(self, Json::Obj(_)) { *self = Json::Obj(Vec::new()); }
        if let Json::Obj(o) = self {
            match o.iter_mut().find(|(k, _)| k == key) {
                Some(p) => p.1 = value,
                None => o.push((key.to_string(), value)),
            }
        }
    }
    pub fn push(&mut self, value: Json) {
        if !matches!(self, Json::Arr(_)) { *self = Json::Arr(Vec::new()); }
        if let Json::Arr(a) = self { a.push(value); }
    }
    pub fn to_string(&self) -> String {
        let mut out = String::new();
        write(self, &mut out);
        out
    }
}

impl core::ops::Index<&str> for Json {
    type Output = Json;
    fn index(&self, key: &str) -> &Json { self.get(key).unwrap_or(&NULL) }
}

impl core::ops::Index<usize> for Json {
    type Output = Json;
    fn index(&self, index: usize) -> &Json { self.at(index).unwrap_or(&NULL) }
}

pub fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

pub fn str(s: &str) -> Json { Json::Str(s.to_string()) }

pub fn num(x: f64) -> Json { Json::Num(x) }
