//! The memory of one channel on Ada under GSP-RM, as nouveau lays it out
//! (fifo_gv100.c, fifo_ga100.c, vmmgp100.c, vmmgf100.c, r535 fifo.c).

use alloc::{vec, vec::Vec};

/// Instance block size: gf100_chan_inst (0x1000 bytes).
pub const INSTANCE_BYTES: u64 = 0x1000;
/// RAMFC at the start of the instance block (r535_chan_alloc ramfcMem.size).
pub const RAMFC_BYTES: u64 = 0x200;
/// One channel's USERD: gv100_chan_userd.size.
pub const USERD_BYTES: u64 = 0x200;
/// CHID_PER_USERD of r535 fifo.c: eight USERDs share one 4 KiB page.
pub const CHID_PER_USERD: u32 = 8;

/// USERD words gf100_chan_userd_clear zeroes, by their offset in a USERD.
pub const USERD_PUT: u64 = 0x040;
pub const USERD_GET: u64 = 0x044;
pub const USERD_REF: u64 = 0x048;
pub const USERD_PUT_HI: u64 = 0x04c;
pub const USERD_REF_THRESHOLD: u64 = 0x050;
pub const USERD_TOP_LEVEL_GET: u64 = 0x058;
pub const USERD_TOP_LEVEL_GET_HI: u64 = 0x05c;
pub const USERD_GET_HI: u64 = 0x060;
/// GP_GET: the GPFIFO entry the card reads next.
pub const USERD_GP_GET: u64 = 0x088;
/// GP_PUT: one past the last GPFIFO entry the host has written.
pub const USERD_GP_PUT: u64 = 0x08c;
pub const USERD_CLEARED: [u64; 10] = [0x040, 0x044, 0x048, 0x04c, 0x050, 0x058, 0x05c, 0x060, 0x088, 0x08c];

/// gf100_vmm_join_: the page directory base (wo64) and the address limit minus one (wo64).
pub const PDB_OFFSET: u64 = 0x200;
pub const LIMIT_OFFSET: u64 = 0x208;
/// gp100_vmm_join: the VER2 bit and the 64 KiB big-page bit.
pub const PDB_VER2: u64 = 1 << 10;
pub const PDB_BIG_PAGE_64K: u64 = 1 << 11;

/// The USERD of `chid` in its USERD page: page + (chid % 8) * 0x200 (r535_chan_alloc userd_i).
pub fn userd_address(userd_page: u64, chid: u32) -> u64 {
    userd_page.wrapping_add((chid % CHID_PER_USERD) as u64 * USERD_BYTES)
}

/// The words gp100_vmm_join writes into the instance block: a VRAM target (0, no VOL bit),
/// no fault replay, VER2 | 64 KiB, the page directory ORed in as-is, then the limit minus one.
pub fn join(page_directory: u64, address_limit: u64) -> Vec<(u64, u32)> {
    let base = PDB_VER2 | PDB_BIG_PAGE_64K | page_directory;
    let limit = address_limit.wrapping_sub(1);
    vec![
        (PDB_OFFSET, base as u32),
        (PDB_OFFSET + 4, (base >> 32) as u32),
        (LIMIT_OFFSET, limit as u32),
        (LIMIT_OFFSET + 4, (limit >> 32) as u32),
    ]
}

/// One GPFIFO entry. The sources given do not show its format: this is the class
/// headers' GP_ENTRY. Entry0 holds GET, the VA's bits 31:2. Entry1 holds GET_HI, the
/// VA's bits 39:32, in bits 7:0, and LENGTH, in 32-bit words, in bits 30:10.
///
/// Returns None when the VA does not fit 40 bits, is not 4-byte aligned, or the word
/// count does not fit LENGTH's 21 bits: no bit is ever dropped silently.
pub fn gpfifo_entry(pushbuffer_va: u64, words: u32) -> Option<[u8; 8]> {
    if pushbuffer_va >= 1 << 40 || pushbuffer_va & 3 != 0 || words > 0x1F_FFFF {
        return None;
    }
    let e0 = pushbuffer_va as u32;
    let e1 = ((pushbuffer_va >> 32) as u32) | (words << 10);
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&e0.to_le_bytes());
    b[4..].copy_from_slice(&e1.to_le_bytes());
    Some(b)
}
