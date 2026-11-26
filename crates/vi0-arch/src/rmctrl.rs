//! The GSP_RM_CONTROL request and its reply, as nouveau's `r535_gsp_rpc_rm_ctrl_get`
//! and `r535_gsp_rpc_rm_ctrl_push` (`r535/ctrl.c`) build and read them.

use alloc::vec::Vec;
use core::fmt;

/// Size of `rpc_gsp_rm_control_v03_00` before `params`: 24 bytes.
/// hClient@0, hObject@4, cmd@8, status@12, paramsSize@16, flags@20.
pub const CTRL_HEADER_LEN: usize = 24;

/// What was wrong with a control reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { len: usize },
    ParamsTooLong { params_size: u32, available: usize },
    Status { status: u32, cmd: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooShort { len } => write!(
                f,
                "the control reply is {len} bytes, shorter than the {CTRL_HEADER_LEN}-byte header"
            ),
            Error::ParamsTooLong { params_size, available } => write!(
                f,
                "the control reply says paramsSize {params_size}, but only {available} bytes follow the header"
            ),
            Error::Status { status, cmd } => write!(
                f,
                "the control command {cmd:#010x} failed with status {status:#x} ({})",
                status_name(*status)
            ),
        }
    }
}

/// One parsed `rpc_gsp_rm_control_v03_00` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlReply<'a> {
    pub status: u32,
    pub cmd: u32,
    pub params: &'a [u8],
}

fn u32_at(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes(s.try_into().ok()?))
}

/// The request's parameter bytes: the header as nouveau fills it, then `params`.
pub fn control(client: u32, object: u32, cmd: u32, params: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(CTRL_HEADER_LEN + params.len());
    for w in [client, object, cmd, 0, params.len() as u32, 0] {
        v.extend_from_slice(&w.to_le_bytes());
    }
    v.extend_from_slice(params);
    v
}

/// Reads a control reply; a non-zero status is `Error::Status`.
pub fn control_reply(bytes: &[u8]) -> Result<ControlReply<'_>, Error> {
    let short = Error::TooShort { len: bytes.len() };
    if bytes.len() < CTRL_HEADER_LEN {
        return Err(short);
    }
    let cmd = u32_at(bytes, 8).ok_or(short)?;
    let status = u32_at(bytes, 12).ok_or(short)?;
    let params_size = u32_at(bytes, 16).ok_or(short)?;
    let rest = bytes.get(CTRL_HEADER_LEN..).unwrap_or(&[]);
    let params = rest
        .get(..params_size as usize)
        .ok_or(Error::ParamsTooLong { params_size, available: rest.len() })?;
    if status != 0 {
        return Err(Error::Status { status, cmd });
    }
    Ok(ControlReply { status, cmd, params })
}

/// NV_OK and the NV_ERR codes a first conversation is likely to meet.
pub fn status_name(status: u32) -> &'static str {
    match status {
        0 => "NV_OK",
        0x1F => "NV_ERR_INVALID_ARGUMENT",
        0x22 => "NV_ERR_INVALID_CLASS",
        0x23 => "NV_ERR_INVALID_CLIENT",
        0x24 => "NV_ERR_INVALID_COMMAND",
        0x51 => "NV_ERR_NO_MEMORY",
        0x55 => "NV_ERR_NOT_READY",
        0x56 => "NV_ERR_NOT_SUPPORTED",
        0x57 => "NV_ERR_OBJECT_NOT_FOUND",
        0x66 => "NV_ERR_TIMEOUT_RETRY",
        0xFFFF => "NV_ERR_GENERIC",
        _ => "unknown",
    }
}
