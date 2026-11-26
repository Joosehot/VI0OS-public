//! Making a channel in the running GSP-RM firmware, in the order of nouveau's
//! `r535_chan_ramfc_write` (`r535/fifo.c`): the channel's GSP_RM_ALLOC
//! (`r535_chan_alloc`), then NVA06F_CTRL_CMD_BIND, then NVA06F_CTRL_CMD_GPFIFO_SCHEDULE.

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::rmsession::Transport;

/// The ready parameter bytes: one GSP_RM_ALLOC request, then two GSP_RM_CONTROL requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requests { pub channel: Vec<u8>, pub bind: Vec<u8>, pub schedule: Vec<u8> }

/// The parameter bytes of the three replies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replies { pub channel: Vec<u8>, pub bind: Vec<u8>, pub schedule: Vec<u8> }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step { Channel, Bind, Schedule }

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::Channel => "channel (AMPERE_CHANNEL_GPFIFO_A)",
            Step::Bind => "NVA06F_CTRL_CMD_BIND",
            Step::Schedule => "NVA06F_CTRL_CMD_GPFIFO_SCHEDULE",
        }
    }

    /// The RPC function number the step is sent with.
    pub fn function(self) -> u32 {
        match self {
            Step::Channel => crate::rpc::GSP_RM_ALLOC,
            _ => crate::rpc::GSP_RM_CONTROL,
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

/// Sends one request; the status is read at offset 16 (alloc) or 12 (control) for the log.
fn send(t: &mut impl Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    log(&format!("send {}: {} bytes", step.name(), params.len()));
    let reply = t.call(step.function(), params).map_err(|why| Error::Transport { step, why })?;
    if reply.is_empty() {
        return Err(Error::Empty { step });
    }
    let at = if step == Step::Channel { 16 } else { 12 };
    let status = word(&reply, at).unwrap_or(0xFFFF_FFFF);
    log(&format!("reply {}: {} bytes, status 0x{status:08x}", step.name(), reply.len()));
    Ok(reply)
}

fn control(t: &mut impl Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    let reply = send(t, step, params, log)?;
    crate::rmctrl::control_reply(&reply).map_err(|error| Error::Control { step, error })?;
    Ok(reply)
}

/// Frees the channel as `r535_chan_ramfc_clear` does; the outcome is only logged.
fn free_channel(t: &mut impl Transport, channel_request: &[u8], log: &mut impl FnMut(&str)) {
    let (Some(client), Some(object)) = (word(channel_request, 0), word(channel_request, 8)) else {
        log("free channel: request too short to read its handles, not freed");
        return;
    };
    let params = crate::rmalloc::free(client, 0, object);
    log(&format!("send free channel 0x{object:08x} of client 0x{client:08x}: {} bytes", params.len()));
    match t.call(crate::rpc::GSP_RM_FREE, &params) {
        Ok(reply) => match crate::rmalloc::free_reply(&reply) {
            Ok(()) => log(&format!("reply free channel: {} bytes, status 0x00000000", reply.len())),
            Err(e) => log(&format!("free channel failed: {e}")),
        },
        Err(why) => log(&format!("free channel failed in the transport: {why}")),
    }
}

/// Sends the three requests in order and stops at the first failure.
pub fn run(transport: &mut impl Transport, requests: &Requests, log: &mut impl FnMut(&str)) -> Result<Replies, Error> {
    let channel = send(transport, Step::Channel, &requests.channel, log)?;
    crate::rmalloc::alloc_reply(&channel).map_err(|error| Error::Alloc { step: Step::Channel, error })?;
    let controls = control(transport, Step::Bind, &requests.bind, log)
        .and_then(|bind| Ok((bind, control(transport, Step::Schedule, &requests.schedule, log)?)));
    match controls {
        Ok((bind, schedule)) => Ok(Replies { channel, bind, schedule }),
        Err(e) => {
            free_channel(transport, &requests.channel, log);
            Err(e)
        }
    }
}
