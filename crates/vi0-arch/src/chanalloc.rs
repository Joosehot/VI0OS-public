//! The request that makes a channel and the two controls that bind and schedule it,
//! as nouveau's `r535_chan_alloc` and `r535_chan_ramfc_write` (`r535/fifo.c`) build them.

use alloc::{vec, vec::Vec};

/// The channel class GA1xx/AD10x use under GSP-RM (`ga1xx_gpu.fifo.chan.class`, class.h).
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xC56F;
/// `CHID_PER_USERD` in fifo.c: channels sharing one USERD page.
pub const CHID_PER_USERD: u32 = 8;
/// Size of `NV_CHANNEL_ALLOC_PARAMS`: 360 bytes. hObjectError 0, hObjectBuffer 4,
/// gpFifoOffset 8, gpFifoEntries 16, flags 20, hContextShare 24, hVASpace 28,
/// hUserdMemory[8] 32, userdOffset[8] 64, engineType 128, cid 132, subDeviceId 136,
/// hObjectEccError 140, instanceMem 144, userdMem 168, ramfcMem 192, mthdbufMem 216,
/// hPhysChannelGroup 240, internalFlags 244, errorNotifierMem 248,
/// eccErrorNotifierMem 272, ProcessID 296, SubProcessID 300, encryptIv 304,
/// decryptIv 316, hmacNonce 328.
pub const ALLOC_PARAMS_LEN: usize = 360;
/// The ramfcMem size r535_chan_alloc gives.
pub const RAMFC_BYTES: u64 = 0x200;
/// NVA06F_CTRL_CMD_BIND (nvrm/fifo.h).
pub const NVA06F_CTRL_CMD_BIND: u32 = 0xA06F_0104;
/// NVA06F_CTRL_CMD_GPFIFO_SCHEDULE (nvrm/fifo.h).
pub const NVA06F_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;

/// What a channel is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Channel {
    pub chid: u32,
    pub engine_type: u32,
    pub runq: u32,
    pub privileged: bool,
    /// The address space's handle.
    pub vaspace: u32,
    pub gpfifo_va: u64,
    pub gpfifo_bytes: u32,
    /// VRAM address.
    pub instance: u64,
    pub instance_bytes: u64,
    /// VRAM address of this channel's USERD.
    pub userd: u64,
    pub userd_bytes: u64,
    /// System memory address.
    pub method_buffer: u64,
    pub method_buffer_bytes: u64,
}

/// NVKM_RM_CHAN(chid): the channel object's handle.
pub fn handle(chid: u32) -> u32 {
    0xF1F0_0000 | chid
}

/// NVOS04_FLAGS as r535_chan_alloc sets them; every other field is its FALSE/DEFAULT 0.
/// GROUP_CHANNEL_RUNQUEUE 4:4, PRIVILEGED_CHANNEL 5:5, USERD_INDEX_VALUE 10:8,
/// USERD_INDEX_PAGE_VALUE 20:12, USERD_INDEX_PAGE_FIXED 21:21 = TRUE.
pub fn flags(channel: &Channel) -> u32 {
    let i = channel.chid % CHID_PER_USERD;
    let p = channel.chid / CHID_PER_USERD;
    ((channel.runq & 1) << 4)
        | ((channel.privileged as u32) << 5)
        | ((i & 7) << 8)
        | ((p & 0x1FF) << 12)
        | (1 << 21)
}

/// NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS: PRIVILEGE 1:0 (USER 0, ADMIN 1),
/// ERROR_NOTIFIER_TYPE 3:2 = NONE (1), ECC_ERROR_NOTIFIER_TYPE 5:4 = NONE (1).
pub fn internal_flags(privileged: bool) -> u32 {
    privileged as u32 | (1 << 2) | (1 << 4)
}

fn put32(b: &mut [u8], off: usize, v: u32) {
    if let Some(s) = b.get_mut(off..off + 4) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

fn put64(b: &mut [u8], off: usize, v: u64) {
    if let Some(s) = b.get_mut(off..off + 8) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

/// `NV_MEMORY_DESC_PARAMS`, 24 bytes: base 0, size 8, addressSpace 16, cacheAttrib 20.
fn desc(b: &mut [u8], off: usize, base: u64, size: u64, space: u32, cache: u32) {
    put64(b, off, base);
    put64(b, off + 8, size);
    put32(b, off + 16, space);
    put32(b, off + 20, cache);
}

/// NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS with the fields r535_chan_alloc sets.
pub fn alloc_params(channel: &Channel) -> Vec<u8> {
    let mut b = vec![0u8; ALLOC_PARAMS_LEN];
    put64(&mut b, 8, channel.gpfifo_va);
    put32(&mut b, 16, channel.gpfifo_bytes / 8);
    put32(&mut b, 20, flags(channel));
    put32(&mut b, 28, channel.vaspace);
    put32(&mut b, 128, channel.engine_type);
    desc(&mut b, 144, channel.instance, channel.instance_bytes, 2, 1);
    desc(&mut b, 168, channel.userd, channel.userd_bytes, 2, 1);
    desc(&mut b, 192, channel.instance, RAMFC_BYTES, 2, 1);
    desc(&mut b, 216, channel.method_buffer, channel.method_buffer_bytes, 1, 0);
    put32(&mut b, 244, internal_flags(channel.privileged));
    b
}

/// NVA06F_CTRL_BIND_PARAMS, 4 bytes: engineType 0.
pub fn bind_params(engine_type: u32) -> Vec<u8> {
    engine_type.to_le_bytes().to_vec()
}

/// NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS, 2 bytes: bEnable 0, bSkipSubmit 1 (left 0).
pub fn schedule_params(enable: bool) -> Vec<u8> {
    vec![enable as u8, 0]
}
