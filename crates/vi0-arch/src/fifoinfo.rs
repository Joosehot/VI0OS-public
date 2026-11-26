//! What GSP-RM says of the card's engines and run lists, and the CE fault method
//! buffer size, as nouveau's `r535_fifo_runl_ctor` (`r535/fifo.c`) asks for them.

use alloc::{string::String, vec::Vec};
use core::fmt;

/// NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE (nvrm/fifo.h).
pub const GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
/// NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE (nvrm/fifo.h).
pub const GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2a08;
/// NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_MAX_ENTRIES.
pub const MAX_ENTRIES: usize = 32;
/// `NV2080_CTRL_FIFO_DEVICE_ENTRY`: 100 bytes (engineData[16] 0, pbdmaIds[2] 64,
/// pbdmaFaultIds[2] 72, numPbdmas 80, engineName[16] 84).
pub const ENTRY_LEN: usize = 100;
/// `NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS`: baseIndex 0, numEntries 4,
/// bMore 8 (one byte, padded to 12), entries 12.
pub const ENTRIES_OFFSET: usize = 12;
/// The whole table params: 12 + 32 * 100 = 3212 bytes.
pub const TABLE_PARAMS_LEN: usize = ENTRIES_OFFSET + MAX_ENTRIES * ENTRY_LEN;
/// `NV2080_CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE_PARAMS`: size 0; 4 bytes.
pub const METHOD_BUFFER_PARAMS_LEN: usize = 4;

/// What was wrong with a reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { what: &'static str, len: usize, need: usize },
    TooManyEntries { count: u32, max: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooShort { what, len, need } => {
                write!(f, "the {what} reply is {len} bytes, shorter than the {need} bytes it must hold")
            }
            Error::TooManyEntries { count, max } => write!(
                f,
                "the device info table says it has {count} entries, but its array holds only {max}"
            ),
        }
    }
}

/// The fields `r535_fifo_runl_ctor` reads of one device info entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Engine {
    /// The NV2080_ENGINE_TYPE translated from ENGINE_INFO_TYPE_RM_ENGINE_TYPE (2); 0 when unknown.
    pub engine_type: u32,
    /// ENGINE_INFO_TYPE_ENG_DESC (0); nouveau keeps it in `engn->rm.desc` and
    /// `r535_fifo_ectx_size` matches it against `constructedFalconsTable[i].engDesc`.
    pub eng_desc: u32,
    /// ENGINE_INFO_TYPE_RUNLIST (3).
    pub runlist: u32,
    /// ENGINE_INFO_TYPE_RUNLIST_PRI_BASE (11).
    pub runlist_pri_base: u32,
    /// ENGINE_INFO_TYPE_MMU_FAULT_ID (4).
    pub mmu_fault_id: u32,
    /// ENGINE_INFO_TYPE_INSTANCE_ID (10).
    pub inst: u32,
    /// ENGINE_INFO_TYPE_RESET (6).
    pub reset: u32,
    /// engineName, up to its first NUL.
    pub name: String,
}

/// One reply of the table: its engines, whether more follow, and the index to ask from next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub engines: Vec<Engine>,
    pub more: bool,
    pub next_index: u32,
}

/// RM_ENGINE_TYPE to NV2080_ENGINE_TYPE (nvrm/engine.h): GR and COPY are equal,
/// NVDEC0 (0x1d) through OFA (0x3d) are ten lower.
pub fn rm_to_nv2080(rm_engine_type: u32) -> Option<u32> {
    match rm_engine_type {
        0x01..=0x12 => Some(rm_engine_type),
        0x1d..=0x3d => Some(rm_engine_type - 10),
        _ => None,
    }
}

/// The NV2080_ENGINE_TYPE name without its prefix; "unknown" otherwise.
pub fn engine_type_name(engine_type: u32) -> &'static str {
    const NAMES: [&str; 0x33] = [
        "GR0", "GR1", "GR2", "GR3", "GR4", "GR5", "GR6", "GR7",
        "COPY0", "COPY1", "COPY2", "COPY3", "COPY4", "COPY5", "COPY6", "COPY7", "COPY8", "COPY9",
        "NVDEC0", "NVDEC1", "NVDEC2", "NVDEC3", "NVDEC4", "NVDEC5", "NVDEC6", "NVDEC7",
        "NVENC0", "NVENC1", "NVENC2", "VP", "ME", "PPP", "MPEG", "SW", "TSEC", "VIC", "MP",
        "SEC2", "HOST", "DPU", "PMU", "FBFLCN",
        "NVJPEG0", "NVJPEG1", "NVJPEG2", "NVJPEG3", "NVJPEG4", "NVJPEG5", "NVJPEG6", "NVJPEG7", "OFA",
    ];
    (engine_type as usize).checked_sub(1).and_then(|i| NAMES.get(i)).copied().unwrap_or("unknown")
}

// Section 2: requests and replies of the two controls r535_fifo_runl_ctor sends.
// Paths are written in full so this section adds no `use` that could clash with section 1.

fn s2_word(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS (3212 bytes), zeroed but for baseIndex@0.
pub fn table_request(base_index: u32) -> alloc::vec::Vec<u8> {
    let mut v = alloc::vec![0u8; TABLE_PARAMS_LEN];
    v[..4].copy_from_slice(&base_index.to_le_bytes());
    v
}

/// Reads the table reply: baseIndex@0, numEntries@4, bMore@8, entries@12 (100 bytes each).
pub fn table_reply(bytes: &[u8]) -> Result<Table, Error> {
    let short = |need: usize| Error::TooShort { what: "device info table", len: bytes.len(), need };
    if bytes.len() < ENTRIES_OFFSET {
        return Err(short(ENTRIES_OFFSET));
    }
    let base = s2_word(bytes, 0).ok_or(short(ENTRIES_OFFSET))?;
    let count = s2_word(bytes, 4).ok_or(short(ENTRIES_OFFSET))?;
    let more = bytes.get(8).is_some_and(|b| *b != 0);
    if count as usize > MAX_ENTRIES {
        return Err(Error::TooManyEntries { count, max: MAX_ENTRIES });
    }
    let need = ENTRIES_OFFSET + count as usize * ENTRY_LEN;
    let mut engines = alloc::vec::Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let e = bytes
            .get(ENTRIES_OFFSET + i * ENTRY_LEN..ENTRIES_OFFSET + (i + 1) * ENTRY_LEN)
            .ok_or(short(need))?;
        // engineData[k] lies at k * 4; ENGINE_INFO_TYPE indices from nvrm/fifo.h.
        let d = |k: usize| s2_word(e, k * 4).unwrap_or(0);
        let raw = e.get(84..100).unwrap_or(&[]);
        let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
        engines.push(Engine {
            engine_type: rm_to_nv2080(d(2)).unwrap_or(0),
            eng_desc: d(0),
            runlist: d(3),
            runlist_pri_base: d(11),
            mmu_fault_id: d(4),
            inst: d(10),
            reset: d(6),
            name: alloc::string::String::from_utf8_lossy(&raw[..end]).into_owned(),
        });
    }
    Ok(Table { engines, more, next_index: base.wrapping_add(count) })
}

/// NV2080_CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE_PARAMS (4 bytes: size@0), zeroed.
pub fn method_buffer_request() -> alloc::vec::Vec<u8> {
    alloc::vec![0u8; METHOD_BUFFER_PARAMS_LEN]
}

/// The method buffer size the firmware answers, in bytes.
pub fn method_buffer_reply(bytes: &[u8]) -> Result<u32, Error> {
    s2_word(bytes, 0).ok_or(Error::TooShort {
        what: "method buffer size",
        len: bytes.len(),
        need: METHOD_BUFFER_PARAMS_LEN,
    })
}

/// One log line an engine.
pub fn describe(engines: &[Engine]) -> alloc::vec::Vec<alloc::string::String> {
    engines
        .iter()
        .map(|e| {
            alloc::format!(
                "{} ({}, type 0x{:x}, desc 0x{:x}): runlist {} at 0x{:08x}, instance {}, mmu fault id {}, reset {}",
                e.name,
                engine_type_name(e.engine_type),
                e.engine_type,
                e.eng_desc,
                e.runlist,
                e.runlist_pri_base,
                e.inst,
                e.mmu_fault_id,
                e.reset
            )
        })
        .collect()
}
