//! The two message queues in the memory the host shares with GSP-RM: the command
//! queue the host writes and the status queue the firmware writes. Layout and rules
//! from nouveau's `r535_gsp_cmdq_push`, `r535_gsp_msgq_wait/peek/recv` (rpc.c) and
//! `r535_gsp_shared_init`; the element header is `GSP_MSG_QUEUE_ELEMENT` (gsp.h).

use alloc::{vec, vec::Vec};
use core::fmt;
use core::sync::atomic::{fence, Ordering};

/// The size of the `GSP_MSG_QUEUE_ELEMENT` header before the RPC (`GSP_MSG_HDR_SIZE`).
pub const HEADER_LEN: usize = 48;
/// One queue slot.
pub const PAGE: usize = 4096;
/// An element is at most 16 pages (`GSP_MSG_MAX_SIZE`).
const MAX_ELEMS: usize = 16;

/// What went wrong with a queue, and the numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Full { needed: u32, free: u32 },
    TooLarge { bytes: usize, max: usize },
    OutOfBounds { offset: usize, len: usize, shared: usize },
    BadLength { length: u32, read_ptr: u32 },
    BadChecksum { value: u32, read_ptr: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Full { needed, free } => write!(f, "the command queue is full: {needed} slots needed, {free} free"),
            Error::TooLarge { bytes, max } => write!(f, "a payload of {bytes} bytes is larger than the {max} an element holds"),
            Error::OutOfBounds { offset, len, shared } => {
                write!(f, "{len} bytes at offset {offset:#x} do not fit in the {shared:#x} bytes of shared memory")
            }
            Error::BadLength { length, read_ptr } => write!(f, "the message at slot {read_ptr} has an impossible length {length:#x}"),
            Error::BadChecksum { value, read_ptr } => write!(f, "the message at slot {read_ptr} fails its checksum ({value:#010x}, not zero)"),
        }
    }
}

/// Where the two queues are in the shared block, and the host's sequence number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Queues {
    cmd_offset: usize,
    stat_offset: usize,
    count: u32,
    sequence: u32,
}

/// The element's checksum as `r535_gsp_cmdq_push` computes it: XOR of the
/// little-endian 64-bit words, upper half XOR lower half.
pub fn checksum(element: &[u8]) -> u32 {
    let sum = element.chunks(8).fold(0u64, |acc, c| {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        acc ^ u64::from_le_bytes(w)
    });
    (sum >> 32) as u32 ^ sum as u32
}

fn rd32(b: &[u8], at: usize) -> Result<u32, Error> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(Error::OutOfBounds { offset: at, len: 4, shared: b.len() })
}

fn wr32(b: &mut [u8], at: usize, v: u32) -> Result<(), Error> {
    let shared = b.len();
    b.get_mut(at..at + 4).ok_or(Error::OutOfBounds { offset: at, len: 4, shared })?.copy_from_slice(&v.to_le_bytes());
    Ok(())
}

impl Queues {
    pub fn new(layout: &crate::gspfw::SharedLayout) -> Queues {
        Queues {
            cmd_offset: layout.cmd_queue_offset as usize,
            stat_offset: layout.stat_queue_offset as usize,
            count: (layout.queue_bytes as usize / PAGE).saturating_sub(1) as u32,
            sequence: 0,
        }
    }

    /// Slots in each queue (`msgCount`).
    pub fn count(&self) -> u32 {
        self.count
    }

    /// The sequence number the next push gets.
    pub fn sequence(&self) -> u32 {
        self.sequence
    }

    fn check(&self, shared: &[u8]) -> Result<(), Error> {
        let len = PAGE * (self.count as usize + 1);
        for q in [self.cmd_offset, self.stat_offset] {
            if q.checked_add(len).map_or(true, |e| e > shared.len()) {
                return Err(Error::OutOfBounds { offset: q, len, shared: shared.len() });
            }
        }
        Ok(())
    }

    fn slot(&self, queue: usize, slot: u32) -> usize {
        queue + PAGE * (1 + slot as usize)
    }

    /// Writes one command element and advances the write pointer; returns it.
    pub fn push(&mut self, shared: &mut [u8], payload: &[u8]) -> Result<u32, Error> {
        let max = MAX_ELEMS * PAGE - HEADER_LEN;
        if payload.len() > max {
            return Err(Error::TooLarge { bytes: payload.len(), max });
        }
        self.check(shared)?;
        let c = self.count;
        let elems = (HEADER_LEN + payload.len()).div_ceil(PAGE) as u32;
        let wptr = rd32(shared, self.cmd_offset + 16)? % c.max(1);
        let rptr = rd32(shared, self.stat_offset + 32)? % c.max(1);
        // The GSP's read pointer is read before the slots it freed are overwritten.
        fence(Ordering::SeqCst);
        let free = if c == 0 { 0 } else { (rptr + c - wptr - 1) % c };
        if free < elems {
            return Err(Error::Full { needed: elems, free });
        }
        let mut el = vec![0u8; elems as usize * PAGE];
        el[36..40].copy_from_slice(&self.sequence.to_le_bytes());
        el[40..44].copy_from_slice(&elems.to_le_bytes());
        el[HEADER_LEN..HEADER_LEN + payload.len()].copy_from_slice(payload);
        let sum = checksum(&el);
        el[32..36].copy_from_slice(&sum.to_le_bytes());
        for (i, page) in el.chunks(PAGE).enumerate() {
            let at = self.slot(self.cmd_offset, (wptr + i as u32) % c);
            shared[at..at + PAGE].copy_from_slice(page);
        }
        // The element is whole in memory before the GSP can see the new write pointer.
        fence(Ordering::SeqCst);
        let new = (wptr + elems) % c;
        wr32(shared, self.cmd_offset + 16, new)?;
        fence(Ordering::SeqCst);
        self.sequence = self.sequence.wrapping_add(1);
        Ok(new)
    }

    /// The next whole status message without its element header, if one is there.
    pub fn pop(&mut self, shared: &mut [u8]) -> Result<Option<Vec<u8>>, Error> {
        self.check(shared)?;
        let c = self.count;
        if c == 0 {
            return Ok(None);
        }
        let rptr = rd32(shared, self.cmd_offset + 32)? % c;
        let wptr = rd32(shared, self.stat_offset + 16)? % c;
        // The element is read only after the write pointer that published it.
        fence(Ordering::SeqCst);
        let used = (wptr + c - rptr) % c;
        if used == 0 {
            return Ok(None);
        }
        let length = rd32(shared, self.slot(self.stat_offset, rptr) + HEADER_LEN + 8)?;
        let elems = (HEADER_LEN as u64 + length as u64).div_ceil(PAGE as u64);
        if length < 32 || elems > MAX_ELEMS as u64 || elems >= c as u64 {
            return Err(Error::BadLength { length, read_ptr: rptr });
        }
        let elems = elems as u32;
        if elems > used {
            return Ok(None);
        }
        let mut el = Vec::with_capacity(elems as usize * PAGE);
        for i in 0..elems {
            let at = self.slot(self.stat_offset, (rptr + i) % c);
            el.extend_from_slice(&shared[at..at + PAGE]);
        }
        let value = checksum(&el);
        if value != 0 {
            return Err(Error::BadChecksum { value, read_ptr: rptr });
        }
        // The slots are copied before the GSP is told it may reuse them.
        fence(Ordering::SeqCst);
        wr32(shared, self.cmd_offset + 32, (rptr + elems) % c)?;
        fence(Ordering::SeqCst);
        Ok(Some(el[HEADER_LEN..HEADER_LEN + length as usize].to_vec()))
    }
}
