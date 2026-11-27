//! The graphics engine's context buffers: the control
//! NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO, which nouveau's
//! `r535_gr_get_ctxbufs_and_zcull_info` sends to the internal subdevice, and the table and
//! rules of `r535_gr_get_ctxbuf_info` (`r535_gr.c`) that turn its reply into nouveau's list.

use alloc::{format, string::String, vec, vec::Vec};
use core::fmt;

/// NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO (`nvrm/gr.h`).
pub const GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0a32;
/// NV2080_CTRL_INTERNAL_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_COUNT: entries per GPU.
pub const ENGINE_ID_COUNT: usize = 0x19;
/// NV2080_CTRL_INTERNAL_GR_MAX_ENGINES: tables in the parameters.
pub const MAX_ENGINES: usize = 8;
/// NV2080_CTRL_INTERNAL_STATIC_GR_GET_CONTEXT_BUFFERS_INFO_PARAMS: 1600 bytes, 8 tables of
/// 200 bytes (table g at g*200); each holds 25 NV2080_CTRL_INTERNAL_ENGINE_CONTEXT_BUFFER_INFO
/// of 8 bytes (entry i at i*8: size u32 @0, alignment u32 @4).
pub const INFO_PARAMS_LEN: usize = MAX_ENGINES * ENGINE_ID_COUNT * 8;
const TABLE_LEN: usize = ENGINE_ID_COUNT * 8;

/// What was wrong with the reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { len: usize, need: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooShort { len, need } => write!(
                f,
                "the context buffers info reply is {len} bytes, shorter than the {need} bytes of the first GPU's table"
            ),
        }
    }
}

/// One context buffer as nouveau keeps it (`gr->ctxbuf[]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtxBuf {
    /// The index in the firmware's table: NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID.
    pub engine_id: u32,
    /// NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID.
    pub buffer_id: u32,
    pub name: &'static str,
    pub size: u64,
    /// Bytes.
    pub align: u64,
    pub global: bool,
    pub init: bool,
    pub read_only: bool,
}

/// The `map[]` of `r535_gr_get_ctxbuf_info`: engine id, buffer id, name, global, init, ro.
const MAP: [(u32, u32, &str, bool, bool, bool); 8] = [
    (0x00, 0, "MAIN", false, true, false),
    (0x10, 2, "PATCH", false, true, false),
    (0x11, 3, "BUNDLE_CB", true, false, false),
    (0x0d, 4, "PAGEPOOL", true, false, false),
    (0x13, 5, "ATTRIBUTE_CB", true, false, false),
    (0x14, 6, "RTV_CB_GLOBAL", true, false, false),
    (0x17, 9, "FECS_EVENT", true, true, false),
    (0x18, 10, "PRIV_ACCESS_MAP", true, true, true),
];

/// The zeroed parameters of the request.
pub fn info_request() -> Vec<u8> {
    vec![0; INFO_PARAMS_LEN]
}

fn u32_at(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Linux `order_base_2`: the smallest k with 2^k >= n (0 for 0 and 1).
fn order_base_2(n: u64) -> u32 {
    if n <= 1 { 0 } else { 64 - (n - 1).leading_zeros() }
}

/// Reads engineContextBuffersInfo[0] and applies `r535_gr_get_ctxbuf_info` to every entry.
pub fn info_reply(bytes: &[u8]) -> Result<Vec<CtxBuf>, Error> {
    let short = Error::TooShort { len: bytes.len(), need: TABLE_LEN };
    let table = bytes.get(..TABLE_LEN).ok_or(short)?;
    let mut out = Vec::new();
    for i in 0..ENGINE_ID_COUNT as u32 {
        let raw = u32_at(table, i as usize * 8).ok_or(short)?;
        let Some(&(engine_id, buffer_id, name, global, init, read_only)) = MAP.iter().find(|m| m.0 == i) else {
            continue;
        };
        let mut size = raw as u64;
        if buffer_id == 0 {
            size = ((size + 0xFFF) & !0xFFF) + 64 * 0x1000; // per-subctx headers
        }
        let page = if size >= 1 << 21 { 21 } else if size >= 1 << 16 { 16 } else { 12 };
        let shift = if buffer_id == 5 { order_base_2(size) } else { page };
        let b = CtxBuf { engine_id, buffer_id, name, size, align: 1u64 << shift.min(63), global, init, read_only };
        out.push(b);
        if buffer_id == 10 {
            out.push(CtxBuf { buffer_id: 11, name: "UNRESTRICTED_PRIV_ACCESS_MAP", ..b });
        }
    }
    Ok(out)
}

/// One plain line a buffer for a log, sizes in KiB.
pub fn describe(buffers: &[CtxBuf]) -> Vec<String> {
    buffers
        .iter()
        .map(|b| {
            format!(
                "{} (engine 0x{:02x}, buffer {}): {} KiB, align 0x{:x}, {}, {}, {}",
                b.name,
                b.engine_id,
                b.buffer_id,
                b.size.div_ceil(1024),
                b.align,
                if b.global { "global" } else { "local" },
                if b.init { "init" } else { "no init" },
                if b.read_only { "ro" } else { "rw" }
            )
        })
        .collect()
}
