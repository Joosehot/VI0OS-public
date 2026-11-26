//! Pushbuffer words: the method headers nouveau's PUSH_MTHD, PUSH_NINC and PUSH_IMMD
//! write (`push906f.h`, PUSH_HDR over the NV906F_DMA fields of `cl906f.h`).

use alloc::vec::Vec;
use core::fmt;

/// PUSH906F_SUBC_NVA0B5 (and NV90B5): the subchannel of the copy class.
pub const SUBCHANNEL_COPY: u32 = 4;
/// The method that binds a class to a subchannel.
pub const SET_OBJECT: u32 = 0x0000;

/// NV906F_DMA_SEC_OP_INC_METHOD.
const SEC_INC: u32 = 1;
/// NV906F_DMA_SEC_OP_NON_INC_METHOD.
const SEC_NINC: u32 = 3;
/// NV906F_DMA_SEC_OP_IMMD_DATA_METHOD.
const SEC_IMMD: u32 = 4;
/// NV906F_DMA_METHOD_SUBCHANNEL 15:13.
const SUBC_MAX: u32 = 7;
/// NV906F_DMA_METHOD_ADDRESS 11:0, in words, so byte addresses below 0x4000.
const METHOD_LIMIT: u32 = 0x4000;
/// NV906F_DMA_METHOD_COUNT / NV906F_DMA_IMMD_DATA 28:16.
const COUNT_MAX: u32 = 0x1FFF;

/// What did not fit a header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Subchannel { subchannel: u32 },
    Unaligned { method: u32 },
    Method { method: u32 },
    Count { count: u32 },
    Value { value: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Subchannel { subchannel } => write!(f, "subchannel {subchannel} does not fit: at most {SUBC_MAX}"),
            Error::Unaligned { method } => write!(f, "method {method:#06x} is not a multiple of 4 bytes"),
            Error::Method { method } => write!(f, "method {method:#06x} does not fit: it must be below {METHOD_LIMIT:#06x}"),
            Error::Count { count } => write!(f, "count {count} does not fit: at most {COUNT_MAX}"),
            Error::Value { value } => write!(f, "immediate value {value:#x} does not fit: at most {COUNT_MAX:#x}"),
        }
    }
}

fn header(sec_op: u32, subchannel: u32, method: u32, field: u32, value_err: bool) -> Result<u32, Error> {
    if subchannel > SUBC_MAX {
        return Err(Error::Subchannel { subchannel });
    }
    if method % 4 != 0 {
        return Err(Error::Unaligned { method });
    }
    if method >= METHOD_LIMIT {
        return Err(Error::Method { method });
    }
    if field > COUNT_MAX {
        return Err(if value_err { Error::Value { value: field } } else { Error::Count { count: field } });
    }
    Ok(sec_op << 29 | field << 16 | subchannel << 13 | method >> 2)
}

/// PUSH_MTHD header for `count` words to `method`, `method + 4`, ...:
/// `[31:29]=1 INC_METHOD | [28:16] count | [15:13] subchannel | [11:0] method>>2`
pub fn incrementing(subchannel: u32, method: u32, count: u32) -> Result<u32, Error> {
    header(SEC_INC, subchannel, method, count, false)
}

/// PUSH_NINC header for `count` words all to `method`:
/// `[31:29]=3 NON_INC_METHOD | [28:16] count | [15:13] subchannel | [11:0] method>>2`
pub fn non_incrementing(subchannel: u32, method: u32, count: u32) -> Result<u32, Error> {
    header(SEC_NINC, subchannel, method, count, false)
}

/// PUSH_IMMD header carrying `value` itself:
/// `[31:29]=4 IMMD_DATA_METHOD | [28:16] value | [15:13] subchannel | [11:0] method>>2`
pub fn immediate(subchannel: u32, method: u32, value: u32) -> Result<u32, Error> {
    header(SEC_IMMD, subchannel, method, value, true)
}

/// A growing pushbuffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pusher {
    words: Vec<u32>,
}

impl Pusher {
    pub fn new() -> Pusher {
        Pusher { words: Vec::new() }
    }

    /// One incrementing header, then `values`.
    pub fn methods(&mut self, subchannel: u32, method: u32, values: &[u32]) -> Result<(), Error> {
        let count = u32::try_from(values.len()).unwrap_or(u32::MAX);
        let h = incrementing(subchannel, method, count)?;
        self.words.push(h);
        self.words.extend_from_slice(values);
        Ok(())
    }

    /// One immediate-data header.
    pub fn immediate(&mut self, subchannel: u32, method: u32, value: u32) -> Result<(), Error> {
        let h = immediate(subchannel, method, value)?;
        self.words.push(h);
        Ok(())
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The words, little-endian.
    pub fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}
