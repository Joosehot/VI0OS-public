// Portions adapted from Mesa NVK nvk_cmd_dispatch.c, Copyright (c) 2022 Collabora Ltd. and Red Hat Inc., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! Compute channel setup and descriptor launch words, as NVK's
//! nvk_push_dispatch_state_init and nvk_CmdDispatchBase push them for a
//! class at or above AMPERE_COMPUTE_A (method numbers from clc6c0.h).

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::pushbuf::{Pusher, SET_OBJECT};

/// SUBC_NVC6C0 (and every compute class) in nv_push.h.
pub const SUBCHANNEL_COMPUTE: u32 = 1;
/// SEND_PCAS_A takes the address `>> 8` (QMD_ADDRESS_SHIFTED8).
pub const QMD_ALIGN: u64 = 0x100;
/// AMPERE_COMPUTE_A in clc6c0.h.
pub const AMPERE_COMPUTE_A: u32 = 0xC6C0;
/// HOPPER_COMPUTE_A: needs a 4 GiB-aligned shared window and another QMD; not handled.
pub const HOPPER_COMPUTE_A: u32 = 0xCBC0;
/// NVC6C0_SET_SHADER_SHARED_MEMORY_WINDOW_A.
pub const SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02a0;
/// NVC6C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A.
pub const SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07b0;
/// NVC6C0_SEND_PCAS_A.
pub const SEND_PCAS_A: u32 = 0x02b4;
/// NVC6C0_SEND_SIGNALING_PCAS2_B.
pub const SEND_SIGNALING_PCAS2_B: u32 = 0x02c0;
/// NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE.
pub const PCAS_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 3;
/// Shared memory window below Hopper: `0xfe << 24` (nvk_push_dispatch_state_init).
pub const SHARED_WINDOW: u64 = 0xfe << 24;
/// Local memory window: `0xff << 24`.
pub const LOCAL_WINDOW: u64 = 0xff << 24;

/// What could not be pushed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Class { class: u32 },
    Unaligned { address: u64 },
    Address { address: u64 },
    Push(crate::pushbuf::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Class { class } => write!(
                f,
                "compute class {class:#06x} is not handled: it must be at least {AMPERE_COMPUTE_A:#06x} and below {HOPPER_COMPUTE_A:#06x}"
            ),
            Error::Unaligned { address } => {
                write!(f, "descriptor address {address:#x} is not a multiple of {QMD_ALIGN:#x} bytes")
            }
            Error::Address { address } => {
                write!(f, "descriptor address {address:#x} does not fit: shifted right by 8 it must fit 32 bits")
            }
            Error::Push(e) => write!(f, "pushbuffer header: {e}"),
        }
    }
}

impl From<crate::pushbuf::Error> for Error {
    fn from(e: crate::pushbuf::Error) -> Error {
        Error::Push(e)
    }
}

/// SET_OBJECT (class, engine 0), then the shared and local memory windows.
pub fn init_words(compute_class: u32) -> Result<Vec<u32>, Error> {
    if !(AMPERE_COMPUTE_A..HOPPER_COMPUTE_A).contains(&compute_class) {
        return Err(Error::Class { class: compute_class });
    }
    let s = SUBCHANNEL_COMPUTE;
    let mut p = Pusher::new();
    p.methods(s, SET_OBJECT, &[compute_class])?;
    p.methods(s, SET_SHADER_SHARED_MEMORY_WINDOW_A, &[(SHARED_WINDOW >> 32) as u32, SHARED_WINDOW as u32])?;
    p.methods(s, SET_SHADER_LOCAL_MEMORY_WINDOW_A, &[(LOCAL_WINDOW >> 32) as u32, LOCAL_WINDOW as u32])?;
    Ok(p.words().to_vec())
}

/// SEND_PCAS_A with `address >> 8`, then SEND_SIGNALING_PCAS2_B = INVALIDATE_COPY_SCHEDULE.
pub fn launch_words(qmd_address: u64) -> Result<Vec<u32>, Error> {
    if qmd_address % QMD_ALIGN != 0 {
        return Err(Error::Unaligned { address: qmd_address });
    }
    let shifted = u32::try_from(qmd_address >> 8).map_err(|_| Error::Address { address: qmd_address })?;
    let mut p = Pusher::new();
    p.methods(SUBCHANNEL_COMPUTE, SEND_PCAS_A, &[shifted])?;
    p.immediate(SUBCHANNEL_COMPUTE, SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_COPY_SCHEDULE)?;
    Ok(p.words().to_vec())
}

/// Each header (NV906F_DMA fields) and its values, one line each.
pub fn describe(words: &[u32]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let w = words[i];
        i += 1;
        let op = w >> 29;
        let field = (w >> 16) & 0x1FFF;
        let subc = (w >> 13) & 7;
        let mthd = (w & 0xFFF) << 2;
        let form = match op {
            1 => "inc",
            3 => "non-inc",
            4 => "immd",
            5 => "one-inc",
            _ => "other",
        };
        match op {
            4 => out.push(format!("subc {subc} mthd {mthd:#06x} immd value {field:#x}")),
            1 | 3 | 5 => {
                out.push(format!("subc {subc} mthd {mthd:#06x} {form} count {field}"));
                for _ in 0..field {
                    match words.get(i) {
                        Some(v) => out.push(format!("  {v:#010x}")),
                        None => {
                            out.push(String::from("  (data truncated: fewer words than the count)"));
                            break;
                        }
                    }
                    i += 1;
                }
            }
            _ => out.push(format!("word {w:#010x}: other header form {op}")),
        }
    }
    out
}
