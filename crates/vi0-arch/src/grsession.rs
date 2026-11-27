//! Giving a channel its graphics context in the running firmware, in the order of nouveau's
//! `r535_gr_oneinit` after its channel is made (`r535_gr.c`): the NV2080_CTRL_CMD_GPU_PROMOTE_CTX
//! control (`r535_gr_promote_ctx`), then the 3D object (ADA_A on AD10x; its allocation makes
//! GSP-RM build the golden context), then the compute object (ADA_COMPUTE_A). Takes ready
//! parameter bytes; frees nothing on a failure.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

/// The whole parameter bytes of the three requests, in sending order: one GSP_RM_CONTROL,
/// then two GSP_RM_ALLOC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requests { pub promote: Vec<u8>, pub threed: Vec<u8>, pub compute: Vec<u8> }

/// The raw parameter bytes of the three replies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replies { pub promote: Vec<u8>, pub threed: Vec<u8>, pub compute: Vec<u8> }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step { Promote, Threed, Compute }

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::Promote => "GPU_PROMOTE_CTX",
            Step::Threed => "3D object (ADA_A)",
            Step::Compute => "compute object (ADA_COMPUTE_A)",
        }
    }

    /// The RPC function number the step is sent with.
    pub fn function(self) -> u32 {
        match self {
            Step::Promote => crate::rpc::GSP_RM_CONTROL,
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
    /// The firmware answered an allocation with a nonzero status.
    Status { step: Step, status: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Transport { step, why } => write!(f, "{} failed in the transport: {why}", step.name()),
            Error::Empty { step } => write!(f, "{} got an empty reply", step.name()),
            Error::Alloc { step, error } => write!(f, "{} allocation failed: {error}", step.name()),
            Error::Control { step, error } => write!(f, "{} control failed: {error}", step.name()),
            Error::Status { step, status } => write!(
                f,
                "{} allocation returned status 0x{status:08x} ({})",
                step.name(),
                crate::rmalloc::status_name(*status)
            ),
        }
    }
}

/// Sends one request and returns its non-empty reply.
fn send(t: &mut impl crate::rmsession::Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    log(&format!("send {}: {} bytes", step.name(), params.len()));
    let reply = t.call(step.function(), params).map_err(|why| Error::Transport { step, why })?;
    if reply.is_empty() {
        return Err(Error::Empty { step });
    }
    Ok(reply)
}

fn logged(step: Step, len: usize, status: u32, name: &str, log: &mut impl FnMut(&str)) {
    log(&format!("reply {}: {len} bytes, status 0x{status:08x} ({name})", step.name()));
}

/// The promote control, checked as `nvkm_gsp_rm_ctrl_wr` does.
fn control(t: &mut impl crate::rmsession::Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    let reply = send(t, step, params, log)?;
    let status = crate::rmctrl::control_reply(&reply).map_err(|error| Error::Control { step, error })?.status;
    logged(step, reply.len(), status, crate::rmctrl::status_name(status), log);
    Ok(reply)
}

/// One object allocation, checked as `nvkm_gsp_rm_alloc` does: a nonzero status is a failure.
fn alloc(t: &mut impl crate::rmsession::Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    let reply = send(t, step, params, log)?;
    let status = crate::rmalloc::alloc_reply(&reply).map_err(|error| Error::Alloc { step, error })?.status;
    logged(step, reply.len(), status, crate::rmalloc::status_name(status), log);
    if status != 0 {
        return Err(Error::Status { step, status });
    }
    Ok(reply)
}

/// Sends the promote control, the 3D object and the compute object in order and stops at the
/// first failure.
pub fn run(transport: &mut impl crate::rmsession::Transport, requests: &Requests, log: &mut impl FnMut(&str)) -> Result<Replies, Error> {
    let promote = control(transport, Step::Promote, &requests.promote, log)?;
    let threed = alloc(transport, Step::Threed, &requests.threed, log)?;
    let compute = alloc(transport, Step::Compute, &requests.compute, log)?;
    Ok(Replies { promote, threed, compute })
}
