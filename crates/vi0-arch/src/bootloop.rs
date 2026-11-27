//! The conversation that brings GSP-RM up once its RISC-V core runs. The host
//! sends SET_SYSTEM_INFO and SET_REGISTRY. It then reads the status queue until
//! GSP_INIT_DONE, and handles each event the way nouveau's handlers do: it runs
//! the CPU sequencer, logs OS errors and ignores the rest. The steps follow
//! nouveau's `r535_gsp_oneinit`, `r535_gsp_init`, `r535_gsp_rpc_poll` and
//! `r535_gsp_msg_recv` (rm/r535/gsp.c, rpc.c).

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::msgq::Queues;
use crate::nvidia::Mmio;
use crate::{gspfw, msgq, rpc, sequencer};

/// What the conversation needs from the host besides the sequencer's actions.
pub trait Host: sequencer::Host {
    /// The shared block, as the host sees it.
    fn shared(&mut self) -> &mut [u8];
    /// A command was queued: ring the GSP's doorbell (nouveau writes 0 to falcon register 0xc00).
    fn doorbell(&mut self);
    /// Microseconds that only go up.
    fn micros(&mut self) -> u64;
}

/// One message the firmware sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    InitDone,
    Sequencer { commands: usize },
    OsErrorLog(String),
    /// Any other event, with the first bytes of its parameters (64 at most) for a log.
    Other { function: u32, name: &'static str, bytes: usize, head: Vec<u8> },
    /// The answer to a request the host sent (a function below the events' numbers), with its parameter bytes.
    Reply { function: u32, params: Vec<u8> },
}

/// The four queue pointers, in slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pointers {
    pub cmd_write: u32,
    pub cmd_read: u32,
    pub stat_write: u32,
    pub stat_read: u32,
}

/// The step that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Queue(msgq::Error),
    /// Queuing part `part` of the RPC `function` failed; earlier parts are queued.
    Send { function: u32, part: usize, error: msgq::Error },
    Rpc(rpc::Error),
    Sequencer(sequencer::Error),
    Failed { function: u32, result: u32, result_private: u32 },
    Timeout { waited_us: u64, events: Vec<Event>, pointers: Pointers },
}

impl From<msgq::Error> for Error {
    fn from(e: msgq::Error) -> Self {
        Error::Queue(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Queue(e) => write!(f, "GSP boot conversation, message queue: {e}"),
            Error::Send { function, part, error } => write!(
                f,
                "GSP boot conversation, sending {} ({function:#x}) part {part}: {error}",
                rpc::function_name(*function)
            ),
            Error::Rpc(e) => write!(f, "GSP boot conversation, reading a message: {e}"),
            Error::Sequencer(e) => write!(f, "GSP boot conversation, running the CPU sequencer: {e}"),
            Error::Failed { function, result, result_private } => write!(
                f,
                "GSP boot conversation: the firmware answered {} ({function:#x}) with result {result:#x} (private {result_private:#x})",
                rpc::function_name(*function)
            ),
            Error::Timeout { waited_us, events, pointers: p } => {
                write!(
                    f,
                    "GSP boot conversation: no GSP_INIT_DONE after {waited_us} us; command queue write {} read {}, status queue write {} read {}; events seen ({}):",
                    p.cmd_write,
                    p.cmd_read,
                    p.stat_write,
                    p.stat_read,
                    events.len()
                )?;
                for e in events {
                    write!(f, " {e:?};")?;
                }
                Ok(())
            }
        }
    }
}

/// The host's side of the conversation.
pub struct Boot {
    queues: Queues,
    cmd_offset: usize,
    stat_offset: usize,
    rpc_sequence: u32,
}

fn rd32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

impl Boot {
    pub fn new(layout: &gspfw::SharedLayout) -> Boot {
        Boot {
            queues: Queues::new(layout),
            cmd_offset: layout.cmd_queue_offset as usize,
            stat_offset: layout.stat_queue_offset as usize,
            rpc_sequence: 0,
        }
    }

    /// The queue pointers as the shared block holds them (layout from `r535_gsp_shared_init`).
    pub fn pointers(&self, shared: &[u8]) -> Pointers {
        Pointers {
            cmd_write: rd32(shared, self.cmd_offset + 16),
            cmd_read: rd32(shared, self.stat_offset + 32),
            stat_write: rd32(shared, self.stat_offset + 16),
            stat_read: rd32(shared, self.cmd_offset + 32),
        }
    }

    /// Queues one RPC, split into continuation records the way `r535_gsp_rpc_push`
    /// does it, then rings the doorbell. Returns the first part's sequence number.
    pub fn send(&mut self, host: &mut impl Host, function: u32, params: &[u8]) -> Result<u32, Error> {
        let first = self.rpc_sequence;
        for (i, part) in rpc::split(function, first, params, rpc::MAX_MESSAGE).iter().enumerate() {
            if let Err(error) = self.queues.push(host.shared(), part) {
                if i > 0 {
                    // The parts already queued are whole elements: tell the GSP they are there.
                    host.doorbell();
                }
                return Err(Error::Send { function, part: i, error });
            }
            self.rpc_sequence = self.rpc_sequence.wrapping_add(1);
        }
        host.doorbell();
        Ok(first)
    }

    /// Takes one whole message from the status queue and handles it (`r535_gsp_msg_recv`).
    pub fn step(&mut self, io: &mut impl Mmio, host: &mut impl Host) -> Result<Option<Event>, Error> {
        let Some(msg) = self.queues.pop(host.shared())? else { return Ok(None) };
        let (h, params) = rpc::decode(&msg).map_err(Error::Rpc)?;
        if h.result != 0 {
            return Err(Error::Failed { function: h.function, result: h.result, result_private: h.result_private });
        }
        Ok(Some(match h.function {
            rpc::GSP_INIT_DONE => Event::InitDone,
            rpc::GSP_RUN_CPU_SEQUENCER => {
                let cmds = sequencer::parse(params).map_err(Error::Sequencer)?;
                sequencer::run(io, host, &cmds, &mut [0u32; 8]).map_err(Error::Sequencer)?;
                Event::Sequencer { commands: cmds.len() }
            }
            rpc::OS_ERROR_LOG => {
                let text = params.get(12..).unwrap_or(&[]);
                let end = text.iter().position(|b| *b == 0).unwrap_or(text.len());
                Event::OsErrorLog(format!("Xid {}: {}", rd32(params, 0), String::from_utf8_lossy(&text[..end])))
            }
            f if f < rpc::FIRST_EVENT => Event::Reply { function: f, params: params.to_vec() },
            f => Event::Other { function: f, name: rpc::function_name(f), bytes: params.len(), head: params[..params.len().min(64)].to_vec() },
        }))
    }

    /// Sends one request and waits for its answer, as `r535_gsp_rpc_send` does for a request
    /// that has one: what else the firmware says meanwhile is handled as in `step` and
    /// returned beside the answer's parameter bytes.
    pub fn call(&mut self, io: &mut impl Mmio, host: &mut impl Host, function: u32, params: &[u8], timeout_us: u64) -> Result<(Vec<u8>, Vec<Event>), Error> {
        self.send(host, function, params)?;
        let start = host.micros();
        let mut events = Vec::new();
        loop {
            match self.step(io, host)? {
                Some(Event::Reply { function: f, params }) if f == function => return Ok((params, events)),
                Some(e) => events.push(e),
                None => {}
            }
            let waited_us = host.micros().saturating_sub(start);
            if waited_us >= timeout_us {
                let pointers = self.pointers(host.shared());
                return Err(Error::Timeout { waited_us, events, pointers });
            }
        }
    }

    /// Sends the two boot commands, then handles events until GSP_INIT_DONE (`r535_gsp_init`).
    pub fn run(&mut self, io: &mut impl Mmio, host: &mut impl Host, system_info: &[u8], registry: &[u8], timeout_us: u64) -> Result<Vec<Event>, Error> {
        self.send(host, rpc::GSP_SET_SYSTEM_INFO, system_info)?;
        self.send(host, rpc::SET_REGISTRY, registry)?;
        let start = host.micros();
        let mut events = Vec::new();
        loop {
            match self.step(io, host)? {
                Some(Event::InitDone) => {
                    events.push(Event::InitDone);
                    return Ok(events);
                }
                Some(e) => events.push(e),
                None => {}
            }
            let waited_us = host.micros().saturating_sub(start);
            if waited_us >= timeout_us {
                let pointers = self.pointers(host.shared());
                return Err(Error::Timeout { waited_us, events, pointers });
            }
        }
    }
}
