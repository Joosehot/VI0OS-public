//! Making VO's own address space in GSP-RM, in the order of nouveau's
//! `r535_mmu_vaspace_new` (`r535/vmm.c`) for an address space that is not external:
//! a client and a device of its own, the FERMI_VASPACE_A under that device, then
//! NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES on the address space.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

/// The ready parameter bytes: three GSP_RM_ALLOC requests, then one GSP_RM_CONTROL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requests { pub client: Vec<u8>, pub device: Vec<u8>, pub vaspace: Vec<u8>, pub copy_pdes: Vec<u8> }

/// The parameter bytes of the four replies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replies { pub client: Vec<u8>, pub device: Vec<u8>, pub vaspace: Vec<u8>, pub copy_pdes: Vec<u8> }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step { Client, Device, Vaspace, CopyPdes }

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::Client => "client (NV01_ROOT)",
            Step::Device => "device (NV01_DEVICE_0)",
            Step::Vaspace => "address space (FERMI_VASPACE_A)",
            Step::CopyPdes => "COPY_SERVER_RESERVED_PDES",
        }
    }

    /// The RPC function number the step is sent with.
    pub fn function(self) -> u32 {
        match self {
            Step::CopyPdes => crate::rpc::GSP_RM_CONTROL,
            _ => crate::rpc::GSP_RM_ALLOC,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Transport { step: Step, why: String },
    Empty { step: Step },
    Alloc { step: Step, error: crate::rmalloc::Error },
    Control { step: Step, error: crate::rmctrl::Error },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Transport { step, why } => write!(f, "{} failed in the transport: {why}", step.name()),
            Error::Empty { step } => write!(f, "{} got an empty reply", step.name()),
            Error::Alloc { step, error } => write!(f, "{} allocation failed: {error}", step.name()),
            Error::Control { step, error } => write!(f, "{} control failed: {error}", step.name()),
        }
    }
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Sends one step, logs it and its reply, and checks the reply.
fn send(t: &mut impl crate::rmsession::Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    log(&format!("send {}: {} bytes", step.name(), params.len()));
    let reply = t.call(step.function(), params).map_err(|why| Error::Transport { step, why })?;
    if reply.is_empty() {
        return Err(Error::Empty { step });
    }
    let at = if step == Step::CopyPdes { 12 } else { 16 };
    let status = word(&reply, at).unwrap_or(0);
    log(&format!("reply {}: {} bytes, status 0x{status:08x}", step.name(), reply.len()));
    if step == Step::CopyPdes {
        crate::rmctrl::control_reply(&reply).map_err(|error| Error::Control { step, error })?;
    } else {
        crate::rmalloc::alloc_reply(&reply).map_err(|error| Error::Alloc { step, error })?;
    }
    Ok(reply)
}

/// Frees one object made earlier, its handles read from its own request header
/// (as nvkm_gsp_rm_free does on the error paths). The result is only logged.
fn free(t: &mut impl crate::rmsession::Transport, step: Step, request: &[u8], log: &mut impl FnMut(&str)) {
    let (Some(client), Some(parent), Some(object)) = (word(request, 0), word(request, 4), word(request, 8)) else {
        log(&format!("free {}: request too short to read its handles, not freed", step.name()));
        return;
    };
    let params = crate::rmalloc::free(client, parent, object);
    log(&format!("send free {} 0x{object:08x} of client 0x{client:08x}: {} bytes", step.name(), params.len()));
    match t.call(crate::rpc::GSP_RM_FREE, &params) {
        Ok(reply) => match crate::rmalloc::free_reply(&reply) {
            Ok(()) => log(&format!("reply free {}: {} bytes", step.name(), reply.len())),
            Err(e) => log(&format!("free {} failed: {e}", step.name())),
        },
        Err(why) => log(&format!("free {} failed in the transport: {why}", step.name())),
    }
}

/// Sends the four requests in order; on a failure frees what was made, in reverse.
pub fn run(transport: &mut impl crate::rmsession::Transport, requests: &Requests, log: &mut impl FnMut(&str)) -> Result<Replies, Error> {
    let order = [
        (Step::Client, &requests.client),
        (Step::Device, &requests.device),
        (Step::Vaspace, &requests.vaspace),
        (Step::CopyPdes, &requests.copy_pdes),
    ];
    let mut replies: Vec<Vec<u8>> = Vec::with_capacity(4);
    for (i, (step, params)) in order.iter().enumerate() {
        match send(transport, *step, params, log) {
            Ok(r) => replies.push(r),
            Err(e) => {
                for (s, req) in order[..i].iter().rev() {
                    free(transport, *s, req, log);
                }
                return Err(e);
            }
        }
    }
    let mut it = replies.into_iter();
    let mut next = || it.next().unwrap_or_default();
    Ok(Replies { client: next(), device: next(), vaspace: next(), copy_pdes: next() })
}
