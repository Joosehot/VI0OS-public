//! The copy engine's object on a channel and the commands of one copy, as nouveau's
//! `r535_ce_alloc` (`r535/ce.c`) makes the object and `nve0_bo_move_init` and
//! `nve0_bo_move_copy` (`nouveau_boa0b5.c`) push the commands. Methods from `cla0b5.h`.

use alloc::{format, string::String, vec::Vec};
use core::fmt;

/// AMPERE_DMA_COPY_B (`nvif/class.h`), the `ce.class` `rm_ga1xx.c` selects.
pub const AMPERE_DMA_COPY_B: u32 = 0x0000_C7B5;
/// NV2080_ENGINE_TYPE_COPY0 (`nvrm/engine.h`).
pub const NV2080_ENGINE_TYPE_COPY0: u32 = 0x9;
/// NVA0B5_OFFSET_IN_UPPER, the first of the eight methods `nve0_bo_move_copy` pushes.
pub const OFFSET_IN_UPPER: u32 = 0x0400;
/// NVA0B5_LAUNCH_DMA.
pub const LAUNCH_DMA: u32 = 0x0300;
/// sizeof(NVC0B5_ALLOCATION_PARAMETERS): version and engineType.
pub const ALLOC_PARAMS_LEN: usize = 8;

/// NVA0B5_OFFSET_IN_UPPER_UPPER / OFFSET_OUT_UPPER_UPPER are 7:0: addresses below 1 << 40.
const ADDRESS_LIMIT: u64 = 1 << 40;

// NVA0B5_LAUNCH_DMA fields (cla0b5.h), each value shifted to its low bit.
const DATA_TRANSFER_TYPE_NON_PIPELINED: u32 = 2 << 0; // 1:0
const FLUSH_ENABLE_TRUE: u32 = 1 << 2; // 2:2
const SEMAPHORE_TYPE_NONE: u32 = 0 << 3; // 4:3
const INTERRUPT_TYPE_NONE: u32 = 0 << 5; // 6:5
const SRC_MEMORY_LAYOUT_PITCH: u32 = 1 << 7; // 7:7
const DST_MEMORY_LAYOUT_PITCH: u32 = 1 << 8; // 8:8
const MULTI_LINE_ENABLE_TRUE: u32 = 1 << 9; // 9:9
const REMAP_ENABLE_FALSE: u32 = 0 << 10; // 10:10
const BYPASS_L2_USE_PTE_SETTING: u32 = 0 << 11; // 11:11
const SRC_TYPE_VIRTUAL: u32 = 0 << 12; // 12:12
const DST_TYPE_VIRTUAL: u32 = 0 << 13; // 13:13

/// What was wrong with a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SourceTooHigh { address: u64 },
    DestinationTooHigh { address: u64 },
    ZeroLineLength,
    ZeroLineCount,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::SourceTooHigh { address } => write!(
                f,
                "the source address {address:#x} does not fit 40 bits (the 8-bit OFFSET_IN_UPPER field)"
            ),
            Error::DestinationTooHigh { address } => write!(
                f,
                "the destination address {address:#x} does not fit 40 bits (the 8-bit OFFSET_OUT_UPPER field)"
            ),
            Error::ZeroLineLength => write!(f, "the line length is 0 bytes; a copy needs at least 1"),
            Error::ZeroLineCount => write!(f, "the line count is 0; a copy needs at least 1 line"),
        }
    }
}

/// One pitch copy, addresses in the channel's address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub source: u64,
    pub destination: u64,
    pub pitch: u32,
    pub line_bytes: u32,
    pub lines: u32,
}

/// The object handle VO gives the copy object: 0xCE00_0000 | the class.
pub fn handle() -> u32 {
    0xCE00_0000 | AMPERE_DMA_COPY_B
}

/// NVC0B5_ALLOCATION_PARAMETERS as `r535_ce_alloc` fills it: version 1, engineType COPY0 + n.
pub fn alloc_params(copy_engine: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(ALLOC_PARAMS_LEN);
    v.extend_from_slice(&1u32.to_le_bytes());
    v.extend_from_slice(&NV2080_ENGINE_TYPE_COPY0.wrapping_add(copy_engine).to_le_bytes());
    v
}

/// The whole GSP_RM_ALLOC request: the copy object made under the channel.
pub fn alloc_request(client: u32, channel: u32, copy_engine: u32) -> Vec<u8> {
    crate::rmalloc::alloc(client, channel, handle(), AMPERE_DMA_COPY_B, &alloc_params(copy_engine))
}

/// `nve0_bo_move_init`: method 0x0000 with the low 16 bits of the handle.
pub fn bind_object() -> (u32, u32) {
    (0x0000, handle() & 0xFFFF)
}

/// The first method (OFFSET_IN_UPPER) and the eight values `nve0_bo_move_copy` pushes from it.
pub fn copy_methods(copy: &Copy) -> Result<(u32, Vec<u32>), Error> {
    if copy.source >= ADDRESS_LIMIT {
        return Err(Error::SourceTooHigh { address: copy.source });
    }
    if copy.destination >= ADDRESS_LIMIT {
        return Err(Error::DestinationTooHigh { address: copy.destination });
    }
    if copy.line_bytes == 0 {
        return Err(Error::ZeroLineLength);
    }
    if copy.lines == 0 {
        return Err(Error::ZeroLineCount);
    }
    let values = alloc::vec![
        (copy.source >> 32) as u32,
        copy.source as u32,
        (copy.destination >> 32) as u32,
        copy.destination as u32,
        copy.pitch,
        copy.pitch,
        copy.line_bytes,
        copy.lines,
    ];
    Ok((OFFSET_IN_UPPER, values))
}

/// LAUNCH_DMA and the value `nve0_bo_move_copy` gives it (0x386).
pub fn launch() -> (u32, u32) {
    let value = DATA_TRANSFER_TYPE_NON_PIPELINED
        | FLUSH_ENABLE_TRUE
        | SEMAPHORE_TYPE_NONE
        | INTERRUPT_TYPE_NONE
        | SRC_MEMORY_LAYOUT_PITCH
        | DST_MEMORY_LAYOUT_PITCH
        | MULTI_LINE_ENABLE_TRUE
        | REMAP_ENABLE_FALSE
        | BYPASS_L2_USE_PTE_SETTING
        | SRC_TYPE_VIRTUAL
        | DST_TYPE_VIRTUAL;
    (LAUNCH_DMA, value)
}

/// One plain line for a log.
pub fn describe(copy: &Copy) -> String {
    format!(
        "copy {} lines of {} bytes (pitch {}) from {:#x} to {:#x}",
        copy.lines, copy.line_bytes, copy.pitch, copy.source, copy.destination
    )
}
