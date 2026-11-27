//! NV2080_CTRL_CMD_GPU_PROMOTE_CTX: the control that hands a channel's graphics context
//! buffers to GSP-RM, as nouveau's `r535_gr_promote_ctx` (`r535/gr.c`) fills
//! `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` (`nvrm/fifo.h`, firmware 535.113.01).

use alloc::{vec, vec::Vec};
use core::fmt;

/// NV2080_CTRL_CMD_GPU_PROMOTE_CTX, sent to the channel's subdevice.
pub const PROMOTE_CTX: u32 = 0x2080_012B;
/// `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS`: 560 bytes. engineType 0, hClient 4, ChID 8,
/// hChanClient 12, hObject 16, hVirtMemory 20, virtAddress 24, size 32, entryCount 40,
/// padding 44, promoteEntry[16] 48 (8-byte aligned).
pub const PROMOTE_PARAMS_LEN: usize = 560;
/// `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY`: 32 bytes. gpuPhysAddr 0, gpuVirtAddr 8,
/// size 16, physAttr 24 (u32), bufferId 28 (u16), bInitialize 30, bNonmapped 31.
pub const ENTRY_LEN: usize = 32;
/// NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES.
pub const MAX_ENTRIES: usize = 16;
/// Offset of promoteEntry[0] in the parameters.
pub const ENTRIES_OFFSET: usize = 48;
/// physAttr nouveau writes for an initialised buffer: the memory attribute of its
/// instance (NVKM_MEM_TARGET_INST, video memory) allocation; 0 for the others.
pub const PHYS_ATTR_INIT: u32 = 4;
/// engineType `r535_gr_promote_ctx` sets: NV2080_ENGINE_TYPE_GR0.
pub const ENGINE_TYPE_GR0: u32 = 1;
/// NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP.
pub const PRIV_ACCESS_MAP: u32 = 10;
/// NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_UNRESTRICTED_PRIV_ACCESS_MAP.
pub const UNRESTRICTED_PRIV_ACCESS_MAP: u32 = 11;

/// One context buffer as the promote request carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub buffer_id: u32,
    pub phys_address: u64,
    pub size: u64,
    pub virt_address: u64,
    pub initialize: bool,
    pub nonmapped: bool,
}

/// What was wrong with the entries given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooManyEntries { count: usize, max: usize },
    BufferIdTooLarge { index: usize, buffer_id: u32 },
    /// A buffer that must be mapped was given no GPU virtual address.
    MissingVirtAddress { buffer_id: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::TooManyEntries { count, max } => {
                write!(f, "{count} promote entries given, but the request holds at most {max}")
            }
            Error::BufferIdTooLarge { index, buffer_id } => write!(
                f,
                "promote entry {index} has buffer id {buffer_id:#x}, which does not fit the 16-bit bufferId"
            ),
            Error::MissingVirtAddress { buffer_id } => write!(
                f,
                "promote entry for buffer id {buffer_id:#x} must be mapped, but no GPU virtual address was given"
            ),
        }
    }
}

/// Whether a buffer stays unmapped (bNonmapped), as `r535_gr_promote_ctx` decides it:
/// only PRIV_ACCESS_MAP, and only when this promote allocates the buffer (the golden
/// promote, or a buffer that is not global). UNRESTRICTED_PRIV_ACCESS_MAP and a
/// PRIV_ACCESS_MAP that is not allocated here are mapped.
pub fn must_stay_unmapped(buffer_id: u32, allocated: bool) -> bool {
    allocated && buffer_id == PRIV_ACCESS_MAP
}

/// An entry by `r535_gr_promote_ctx`'s rules: an initialised buffer carries its physical
/// address and size, a mapped one its virtual address, an unmapped one none.
///
/// `allocated` is the reference's `alloc` (`golden || !global`). A non-golden promote must
/// leave out a global UNRESTRICTED_PRIV_ACCESS_MAP altogether (the reference skips it); this
/// function does not drop entries, so the caller must not pass it.
///
/// A mapped buffer must be given its virtual address; without one this returns
/// `Error::MissingVirtAddress`.
pub fn entry_for(
    buffer_id: u32,
    size: u64,
    phys_address: u64,
    virt_address: Option<u64>,
    initialize: bool,
    allocated: bool,
) -> Result<Entry, Error> {
    let nonmapped = must_stay_unmapped(buffer_id, allocated);
    let virt_address = if nonmapped {
        0
    } else {
        virt_address.ok_or(Error::MissingVirtAddress { buffer_id })?
    };
    Ok(Entry {
        buffer_id,
        phys_address: if initialize { phys_address } else { 0 },
        size: if initialize { size } else { 0 },
        virt_address,
        initialize,
        nonmapped,
    })
}

fn put(b: &mut [u8], off: usize, bytes: &[u8]) {
    if let Some(s) = b.get_mut(off..off + bytes.len()) {
        s.copy_from_slice(bytes);
    }
}

/// The whole NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS for `channel` of `client`.
pub fn params(client: u32, channel: u32, entries: &[Entry]) -> Result<Vec<u8>, Error> {
    if entries.len() > MAX_ENTRIES {
        return Err(Error::TooManyEntries { count: entries.len(), max: MAX_ENTRIES });
    }
    let mut b = vec![0u8; PROMOTE_PARAMS_LEN];
    put(&mut b, 0, &ENGINE_TYPE_GR0.to_le_bytes());
    put(&mut b, 12, &client.to_le_bytes());
    put(&mut b, 16, &channel.to_le_bytes());
    put(&mut b, 40, &(entries.len() as u32).to_le_bytes());
    for (index, e) in entries.iter().enumerate() {
        let id = u16::try_from(e.buffer_id).map_err(|_| Error::BufferIdTooLarge { index, buffer_id: e.buffer_id })?;
        let at = ENTRIES_OFFSET + index * ENTRY_LEN;
        put(&mut b, at, &e.phys_address.to_le_bytes());
        put(&mut b, at + 8, &e.virt_address.to_le_bytes());
        put(&mut b, at + 16, &e.size.to_le_bytes());
        let attr = if e.initialize { PHYS_ATTR_INIT } else { 0 };
        put(&mut b, at + 24, &attr.to_le_bytes());
        put(&mut b, at + 28, &id.to_le_bytes());
        put(&mut b, at + 30, &[e.initialize as u8, e.nonmapped as u8]);
    }
    Ok(b)
}
