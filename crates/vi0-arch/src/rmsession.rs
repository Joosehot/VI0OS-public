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
pub enum Error {
    Transport { step: Step, why: String },
    Empty { step: Step },
    /// The allocation reply could not be read, or reported a failure.
    Alloc { step: Step, error: crate::rmalloc::Error },
    /// The allocation reply was read but GSP-RM's status in it is not zero.
    Refused { step: Step, status: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Transport { step, why } => write!(f, "{} failed in the transport: {why}", step.name()),
            Error::Empty { step } => write!(f, "{} got an empty reply", step.name()),
            Error::Alloc { step, error } => write!(f, "{} allocation failed: {error:?}", step.name()),
            Error::Refused { step, status } => write!(
                f,
                "{} refused by GSP-RM: status 0x{status:08x} ({})",
                step.name(),
                crate::rmalloc::status_name(*status)
            ),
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

/// Checks an rpc_gsp_rm_alloc_v03_00 reply and its RM status, as r535_gsp_rpc_rm_alloc_push does.
fn checked(step: Step, reply: Vec<u8>) -> Result<Vec<u8>, Error> {
    match crate::rmalloc::alloc_reply(&reply) {
        Err(error) => Err(Error::Alloc { step, error }),
        Ok(r) if r.status != 0 => Err(Error::Refused { step, status: r.status }),
        Ok(_) => Ok(reply),
    }
}

fn alloc(t: &mut impl Transport, step: Step, params: &[u8], log: &mut impl FnMut(&str)) -> Result<Vec<u8>, Error> {
    one(t, step, params, log).and_then(|reply| checked(step, reply))
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Frees the device after a failed subdevice, as r535_gsp_device_ctor does with
/// nvkm_gsp_rm_free(&device->object). The result is only logged.
fn free_device(t: &mut impl Transport, device_request: &[u8], log: &mut impl FnMut(&str)) {
    let (Some(client), Some(object)) = (word(device_request, 0), word(device_request, 8)) else {
        log("free device: request too short to read its handles, not freed");
        return;
    };
    let params = crate::rmalloc::free(client, 0, object);
    log(&format!("send free device 0x{object:08x} of client 0x{client:08x}: {} bytes", params.len()));
    match t.call(crate::rpc::GSP_RM_FREE, &params) {
        Ok(reply) => log(&format!("reply free device: {} bytes", reply.len())),
        Err(why) => log(&format!("free device failed in the transport: {why}")),
    }
}

/// Sends the four requests in order and stops at the first failure.
pub fn run(transport: &mut impl Transport, requests: &Requests, log: &mut impl FnMut(&str)) -> Result<Replies, Error> {
    let static_info = one(transport, Step::StaticInfo, &requests.static_info, log)?;
    let client = alloc(transport, Step::Client, &requests.client, log)?;
    let device = alloc(transport, Step::Device, &requests.device, log)?;
    let subdevice = match alloc(transport, Step::Subdevice, &requests.subdevice, log) {
        Ok(reply) => reply,
        Err(e) => {
            free_device(transport, &requests.device, log);
            return Err(e);
        }
    };
    Ok(Replies { static_info, client, device, subdevice })
}
