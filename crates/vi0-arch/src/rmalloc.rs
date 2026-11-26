//! GSP_RM_ALLOC and GSP_RM_FREE parameters, as nouveau's `r535_gsp_rpc_rm_alloc_get`,
//! `r535_gsp_rpc_rm_alloc_push` and `r535_gsp_rpc_rm_free` (`r535/alloc.c`) build and read them.

use alloc::vec::Vec;
use core::fmt;

/// `rpc_gsp_rm_alloc_v03_00` before `params`: 32 bytes (hClient 0, hParent 4, hObject 8,
/// hClass 12, status 16, paramsSize 20, flags 24, reserved[4] 28).
pub const ALLOC_HEADER_LEN: usize = 32;
/// `rpc_free_v03_00` = `NVOS00_PARAMETERS_v03_00`: 16 bytes (hRoot 0, hObjectParent 4,
/// hObjectOld 8, status 12).
pub const FREE_LEN: usize = 16;

/// What was wrong with a request's reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { len: usize, need: usize },
    BadParamsSize { params_size: u32, available: usize },
    Status { status: u32, class: u32, object: u32 },
    FreeStatus { status: u32, object: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::TooShort { len, need } => {
                write!(f, "the reply is {len} bytes, shorter than the {need} bytes it must hold")
            }
            Error::BadParamsSize { params_size, available } => write!(
                f,
                "the reply says its params are {params_size} bytes, but only {available} follow the header"
            ),
            Error::Status { status, class, object } => write!(
                f,
                "GSP-RM refused to allocate object {object:#010x} of class {class:#06x}: status {status:#x} ({})",
                status_name(status)
            ),
            Error::FreeStatus { status, object } => write!(
                f,
                "GSP-RM refused to free object {object:#010x}: status {status:#x} ({})",
                status_name(status)
            ),
        }
    }
}

/// The reply to GSP_RM_ALLOC: its status, the object handle and the params the firmware wrote back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocReply<'a> {
    pub status: u32,
    pub object: u32,
    pub params: &'a [u8],
}

fn word(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn put(v: &mut Vec<u8>, words: &[u32]) {
    for w in words {
        v.extend_from_slice(&w.to_le_bytes());
    }
}

/// The GSP_RM_ALLOC parameters: the header (status 0, flags 0, reserved 0), then `params`.
pub fn alloc(client: u32, parent: u32, object: u32, class: u32, params: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(ALLOC_HEADER_LEN + params.len());
    put(&mut v, &[client, parent, object, class, 0, params.len() as u32, 0, 0]);
    v.extend_from_slice(params);
    v
}

/// Reads `rpc_gsp_rm_alloc_v03_00` back from a reply.
pub fn alloc_reply(bytes: &[u8]) -> Result<AllocReply<'_>, Error> {
    let short = Error::TooShort { len: bytes.len(), need: ALLOC_HEADER_LEN };
    if bytes.len() < ALLOC_HEADER_LEN {
        return Err(short);
    }
    let object = word(bytes, 8).ok_or(short)?;
    let class = word(bytes, 12).ok_or(short)?;
    let status = word(bytes, 16).ok_or(short)?;
    let params_size = word(bytes, 20).ok_or(short)?;
    if status != 0 {
        return Err(Error::Status { status, class, object });
    }
    let rest = bytes.get(ALLOC_HEADER_LEN..).unwrap_or(&[]);
    let params = rest
        .get(..params_size as usize)
        .ok_or(Error::BadParamsSize { params_size, available: rest.len() })?;
    Ok(AllocReply { status, object, params })
}

/// The GSP_RM_FREE parameters: `rpc_free_v03_00` with hRoot = `client`, hObjectParent always 0
/// (as `r535_gsp_rpc_rm_free` sets it; `_parent` is ignored), hObjectOld = `object`, status 0.
pub fn free(client: u32, _parent: u32, object: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(FREE_LEN);
    put(&mut v, &[client, 0, object, 0]);
    v
}

/// Reads the status of `NVOS00_PARAMETERS_v03_00` back from a reply.
pub fn free_reply(bytes: &[u8]) -> Result<(), Error> {
    let short = Error::TooShort { len: bytes.len(), need: FREE_LEN };
    let object = word(bytes, 8).ok_or(short)?;
    let status = word(bytes, 12).ok_or(short)?;
    if status != 0 {
        return Err(Error::FreeStatus { status, object });
    }
    Ok(())
}

/// The NV_ERR name of a status a first conversation is likely to meet.
pub fn status_name(status: u32) -> &'static str {
    match status {
        0 => "NV_OK",
        0x1A => "NV_ERR_INSUFFICIENT_RESOURCES",
        0x1F => "NV_ERR_INVALID_ARGUMENT",
        0x22 => "NV_ERR_INVALID_CLASS",
        0x23 => "NV_ERR_INVALID_CLIENT",
        0x33 => "NV_ERR_INVALID_OBJECT_HANDLE",
        0x40 => "NV_ERR_INVALID_STATE",
        0x51 => "NV_ERR_NO_MEMORY",
        0x55 => "NV_ERR_NOT_READY",
        0x56 => "NV_ERR_NOT_SUPPORTED",
        0x66 => "NV_ERR_TIMEOUT_RETRY",
        0xFFFF => "NV_ERR_GENERIC",
        _ => "unknown",
    }
}
