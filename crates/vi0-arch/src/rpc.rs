//! The RPC message that travels in a GSP queue element: the `nvfw_gsp_rpc` header
//! and its parameters, as nouveau's `r535_gsp_rpc_get`, `r535_gsp_rpc_push` and
//! `r535_gsp_msg_recv` (`nvkm/subdev/gsp/rm/r535/rpc.c`) build and read it.
//! Function numbers come from `nvrm/rpcfn.h`, event numbers from `nvrm/msgfn.h`.

use alloc::{vec, vec::Vec};
use core::fmt;

/// Size of `struct nvfw_gsp_rpc`: eight 32-bit words.
pub const HEADER_LEN: usize = 32;
/// The header version `r535_gsp_rpc_get` writes.
pub const HEADER_VERSION: u32 = 0x0300_0000;
/// 'C' 'P' 'R' 'V' packed from the top.
pub const SIGNATURE: u32 = 0x4350_5256;
/// GSP_MSG_MAX_SIZE (16 pages) minus the 48-byte element header (`struct r535_gsp_msg`).
pub const MAX_MESSAGE: usize = 16 * 4096 - 48;

pub const FREE: u32 = 10;
/// nouveau frees RM objects with the plain FREE function.
pub const GSP_RM_FREE: u32 = FREE;
pub const UNLOADING_GUEST_DRIVER: u32 = 47;
pub const GET_GSP_STATIC_INFO: u32 = 65;
pub const CONTINUATION_RECORD: u32 = 71;
pub const GSP_SET_SYSTEM_INFO: u32 = 72;
pub const SET_REGISTRY: u32 = 73;
pub const GSP_RM_CONTROL: u32 = 76;
pub const GSP_RM_ALLOC: u32 = 103;

pub const FIRST_EVENT: u32 = 0x1000;
pub const GSP_INIT_DONE: u32 = 0x1001;
pub const GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
pub const POST_EVENT: u32 = 0x1003;
pub const RC_TRIGGERED: u32 = 0x1004;
pub const MMU_FAULT_QUEUED: u32 = 0x1005;
pub const OS_ERROR_LOG: u32 = 0x1006;
pub const UCODE_LIBOS_PRINT: u32 = 0x100C;
pub const GSP_LOCKDOWN_NOTICE: u32 = 0x101D;
pub const NUM_EVENTS: u32 = 0x101F;

/// `struct nvfw_gsp_rpc`, word by word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub header_version: u32,
    pub signature: u32,
    /// Header plus parameters, in bytes.
    pub length: u32,
    pub function: u32,
    pub result: u32,
    pub result_private: u32,
    pub sequence: u32,
    pub spare: u32,
}

/// What was wrong with a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { len: usize },
    BadSignature { found: u32 },
    BadLength { length: u32, available: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooShort { len } => write!(f, "the message is {len} bytes, shorter than the {HEADER_LEN}-byte RPC header"),
            Error::BadSignature { found } => {
                write!(f, "the RPC signature is {found:#010x}, expected {SIGNATURE:#010x} (CPRV)")
            }
            Error::BadLength { length, available } => write!(
                f,
                "the RPC length is {length} bytes, but it must be at least {HEADER_LEN} and the message has {available}"
            ),
        }
    }
}

impl Header {
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let words = [
            self.header_version,
            self.signature,
            self.length,
            self.function,
            self.result,
            self.result_private,
            self.sequence,
            self.spare,
        ];
        let mut b = [0u8; HEADER_LEN];
        for (slot, w) in b.chunks_exact_mut(4).zip(words) {
            slot.copy_from_slice(&w.to_le_bytes());
        }
        b
    }
}

/// A message as `r535_gsp_rpc_get` fills it: header, then the parameters.
pub fn encode(function: u32, sequence: u32, params: &[u8]) -> Vec<u8> {
    let header = Header {
        header_version: HEADER_VERSION,
        signature: SIGNATURE,
        length: (HEADER_LEN + params.len()) as u32,
        function,
        result: 0xFFFF_FFFF,
        result_private: 0xFFFF_FFFF,
        sequence,
        spare: 0,
    };
    let mut v = Vec::with_capacity(HEADER_LEN + params.len());
    v.extend_from_slice(&header.to_bytes());
    v.extend_from_slice(params);
    v
}

/// Reads the header and returns the parameters `length` covers.
pub fn decode(message: &[u8]) -> Result<(Header, &[u8]), Error> {
    let head = message.get(..HEADER_LEN).ok_or(Error::TooShort { len: message.len() })?;
    let mut w = [0u32; 8];
    for (word, b) in w.iter_mut().zip(head.chunks_exact(4)) {
        *word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    let [header_version, signature, length, function, result, result_private, sequence, spare] = w;
    if signature != SIGNATURE {
        return Err(Error::BadSignature { found: signature });
    }
    let bad = Error::BadLength { length, available: message.len() };
    if (length as usize) < HEADER_LEN {
        return Err(bad);
    }
    let params = message.get(HEADER_LEN..length as usize).ok_or(bad)?;
    let h = Header { header_version, signature, length, function, result, result_private, sequence, spare };
    Ok((h, params))
}

/// The name of a function or event number a boot meets, without its prefix.
pub fn function_name(function: u32) -> &'static str {
    match function {
        FREE => "FREE",
        UNLOADING_GUEST_DRIVER => "UNLOADING_GUEST_DRIVER",
        GET_GSP_STATIC_INFO => "GET_GSP_STATIC_INFO",
        CONTINUATION_RECORD => "CONTINUATION_RECORD",
        GSP_SET_SYSTEM_INFO => "GSP_SET_SYSTEM_INFO",
        SET_REGISTRY => "SET_REGISTRY",
        GSP_RM_CONTROL => "GSP_RM_CONTROL",
        GSP_RM_ALLOC => "GSP_RM_ALLOC",
        GSP_INIT_DONE => "GSP_INIT_DONE",
        GSP_RUN_CPU_SEQUENCER => "GSP_RUN_CPU_SEQUENCER",
        POST_EVENT => "POST_EVENT",
        RC_TRIGGERED => "RC_TRIGGERED",
        MMU_FAULT_QUEUED => "MMU_FAULT_QUEUED",
        OS_ERROR_LOG => "OS_ERROR_LOG",
        UCODE_LIBOS_PRINT => "UCODE_LIBOS_PRINT",
        GSP_LOCKDOWN_NOTICE => "GSP_LOCKDOWN_NOTICE",
        _ => "unknown",
    }
}

/// True for the numbers the firmware sends on its own (msgfn.h).
pub fn is_event(function: u32) -> bool {
    (FIRST_EVENT..NUM_EVENTS).contains(&function)
}

/// The messages that carry `params` when one message holds at most `max_message`
/// bytes: the first with `function`, the rest CONTINUATION_RECORD, as
/// `r535_gsp_rpc_push` sends them, each with the next sequence number.
pub fn split(function: u32, sequence: u32, params: &[u8], max_message: usize) -> Vec<Vec<u8>> {
    if params.is_empty() {
        return vec![encode(function, sequence, params)];
    }
    let chunk = max_message.saturating_sub(HEADER_LEN).max(1);
    params
        .chunks(chunk)
        .enumerate()
        .map(|(i, part)| {
            let f = if i == 0 { function } else { CONTINUATION_RECORD };
            encode(f, sequence.wrapping_add(i as u32), part)
        })
        .collect()
}
