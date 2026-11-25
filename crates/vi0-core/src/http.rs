#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

pub const MAX_HEAD: usize = 16 * 1024;
pub const MAX_BODY: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub version: u8,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn keep_alive(&self) -> bool {
        let c = self.header("connection").unwrap_or("");
        if self.version >= 1 {
            !c.eq_ignore_ascii_case("close")
        } else {
            c.eq_ignore_ascii_case("keep-alive")
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpError {
    BadRequest(String),
    HeadersTooLarge,
    BodyTooLarge,
    UnsupportedVersion,
}

impl HttpError {
    pub fn status(&self) -> u16 {
        match self {
            HttpError::BadRequest(_) => 400,
            HttpError::HeadersTooLarge => 431,
            HttpError::BodyTooLarge => 413,
            HttpError::UnsupportedVersion => 505,
        }
    }
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        _ => "Unknown",
    }
}

pub fn response(status: u16, content_type: &str, body: &[u8], keep_alive: bool) -> Vec<u8> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut out = format!(
        "HTTP/1.1 {} {}\r\ncontent-type: {}\r\ncontent-length: {}\r\nconnection: {}\r\n\r\n",
        status, reason(status), content_type, body.len(), conn
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

pub fn stream_head(status: u16, content_type: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {} {}\r\ncontent-type: {}\r\ntransfer-encoding: chunked\r\ncache-control: no-cache\r\n\r\n",
        status, reason(status), content_type
    )
    .into_bytes()
}

pub fn chunk(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

pub fn last_chunk() -> &'static [u8] {
    b"0\r\n\r\n"
}

pub fn sse(data: &str) -> String {
    let mut out = String::new();
    for line in data.split('\n') {
        out.push_str("data: ");
        out.push_str(line);
        out.push('\n');
    }
    out.push('\n');
    out
}

pub struct Parser {
    buf: Vec<u8>,
    err: Option<HttpError>,
}

fn bad(msg: &str) -> HttpError {
    HttpError::BadRequest(msg.to_string())
}

/// Returns the line starting at `start` (without CR/LF) and the index after it.
fn next_line(buf: &[u8], start: usize) -> Option<(&[u8], usize)> {
    let rel = buf.get(start..)?.iter().position(|&b| b == b'\n')?;
    let mut line = &buf[start..start + rel];
    if line.last() == Some(&b'\r') {
        line = &line[..line.len() - 1];
    }
    Some((line, start + rel + 1))
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn parse_one(buf: &[u8]) -> Result<Option<(Request, usize)>, HttpError> {
    // Find the end of the head.
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut pos = 0;
    loop {
        match next_line(buf, pos) {
            None => {
                if buf.len() > MAX_HEAD {
                    return Err(HttpError::HeadersTooLarge);
                }
                return Ok(None);
            }
            Some((line, next)) => {
                pos = next;
                if pos > MAX_HEAD {
                    return Err(HttpError::HeadersTooLarge);
                }
                if line.is_empty() {
                    break;
                }
                lines.push(line);
            }
        }
    }
    let first = lines.first().ok_or_else(|| bad("empty request line"))?;
    let parts: Vec<&[u8]> = first.split(|&b| b == b' ').collect();
    if parts.len() != 3 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(bad("malformed request line"));
    }
    let version = match parts[2] {
        b"HTTP/1.0" => 0,
        b"HTTP/1.1" => 1,
        v if v.starts_with(b"HTTP/") => return Err(HttpError::UnsupportedVersion),
        _ => return Err(bad("malformed version")),
    };
    let mut headers = Vec::new();
    for line in &lines[1..] {
        let c = line.iter().position(|&b| b == b':').ok_or_else(|| bad("malformed header"))?;
        let name = text(&line[..c]).trim().to_ascii_lowercase();
        if name.is_empty() {
            return Err(bad("empty header name"));
        }
        headers.push((name, text(&line[c + 1..]).trim().to_string()));
    }
    let chunked = headers
        .iter()
        .any(|(n, v)| n == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));
    let mut length: Option<usize> = None;
    for (n, v) in &headers {
        if n == "content-length" {
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad("invalid content-length"));
            }
            let l: usize = v.parse().map_err(|_| HttpError::BodyTooLarge)?;
            if length.map_or(false, |o| o != l) {
                return Err(bad("conflicting content-length"));
            }
            length = Some(l);
        }
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let (line, next) = match next_line(buf, pos) {
                Some(x) => x,
                None => return Ok(None),
            };
            let s = text(line);
            let size_s = s.split(';').next().unwrap_or("").trim();
            if size_s.is_empty() || !size_s.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(bad("invalid chunk size"));
            }
            let size = usize::from_str_radix(size_s, 16).map_err(|_| HttpError::BodyTooLarge)?;
            pos = next;
            if size == 0 {
                // Skip trailers up to the blank line.
                loop {
                    match next_line(buf, pos) {
                        None => return Ok(None),
                        Some((l, n)) => {
                            pos = n;
                            if l.is_empty() {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            if size > MAX_BODY || body.len() + size > MAX_BODY {
                return Err(HttpError::BodyTooLarge);
            }
            if buf.len() < pos + size {
                return Ok(None);
            }
            body.extend_from_slice(&buf[pos..pos + size]);
            pos += size;
            match next_line(buf, pos) {
                None => return Ok(None),
                Some((l, n)) => {
                    if !l.is_empty() {
                        return Err(bad("missing chunk terminator"));
                    }
                    pos = n;
                }
            }
        }
    } else if let Some(l) = length {
        if l > MAX_BODY {
            return Err(HttpError::BodyTooLarge);
        }
        if buf.len() < pos + l {
            return Ok(None);
        }
        body.extend_from_slice(&buf[pos..pos + l]);
        pos += l;
    }
    let req = Request {
        method: text(parts[0]),
        path: text(parts[1]),
        version,
        headers,
        body,
    };
    Ok(Some((req, pos)))
}

impl Parser {
    pub fn new() -> Parser {
        Parser { buf: Vec::new(), err: None }
    }

    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<Request>, HttpError> {
        if let Some(e) = &self.err {
            return Err(e.clone());
        }
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        loop {
            match parse_one(&self.buf) {
                Ok(Some((req, used))) => {
                    self.buf.drain(..used);
                    out.push(req);
                }
                Ok(None) => return Ok(out),
                Err(e) => {
                    self.err = Some(e.clone());
                    self.buf.clear();
                    return Err(e);
                }
            }
        }
    }

    pub fn buffered(&self) -> usize {
        self.buf.len()
    }
}
