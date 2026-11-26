//! The first conversation after GSP_INIT_DONE, in nouveau's order (r535_gsp_oneinit,
//! r535_gsp_get_static_info, r535_gsp_client_ctor, r535_gsp_device_ctor,
//! r535_gsp_subdevice_ctor): static info, then client, device and subdevice.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

/// Sends one RPC and returns the parameter bytes of its reply.
pub trait Transport {
    fn call(&mut self, function: u32, params: &[u8]) -> Result<Vec<u8>, String>;
}

/// The ready parameter bytes of the four requests, in sending order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requests { pub static_info: Vec<u8>, pub client: Vec<u8>, pub device: Vec<u8>, pub subdevice: Vec<u8> }

/// The parameter bytes of the four replies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replies { pub static_info: Vec<u8>, pub client: Vec<u8>, pub device: Vec<u8>, pub subdevice: Vec<u8> }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step { StaticInfo, Client, Device, Subdevice }

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::StaticInfo => "GET_GSP_STATIC_INFO",
            Step::Client => "client (NV01_ROOT)",
            Step::Device => "device (NV01_DEVICE_0)",
            Step::Subdevice => "subdevice (NV20_SUBDEVICE_0)",
        }
    }

    /// The RPC function number the step is sent with.
    pub fn function(self) -> u32 {
        match self {
            Step::StaticInfo => crate::rpc::GET_GSP_STATIC_INFO,
            _ => crate::rpc::GSP_RM_ALLOC,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error { Transport { step: Step, why: String }, Empty { step: Step } }

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Transport { step, why } => write!(f, "{} failed in the transport: {why}", step.name()),
            Error::Empty { step } => write!(f, "{} got an empty reply", step.name()),
        }
    }
}

fn one(t: &mut impl Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    log(&format!("send {}: {} bytes", step.name(), params.len()));
    let reply = t.call(step.function(), params).map_err(|why| Error::Transport { step, why })?;
    if reply.is_empty() {
        return Err(Error::Empty { step });
    }
    log(&format!("reply {}: {} bytes", step.name(), reply.len()));
    Ok(reply)
}

/// Sends the four requests in order and stops at the first failure.
pub fn run(transport: &mut impl Transport, requests: &Requests, log: &mut impl FnMut(&str)) -> Result<Replies, Error> {
    let static_info = one(transport, Step::StaticInfo, &requests.static_info, log)?;
    let client = one(transport, Step::Client, &requests.client, log)?;
    let device = one(transport, Step::Device, &requests.device, log)?;
    let subdevice = one(transport, Step::Subdevice, &requests.subdevice, log)?;
    Ok(Replies { static_info, client, device, subdevice })
}
