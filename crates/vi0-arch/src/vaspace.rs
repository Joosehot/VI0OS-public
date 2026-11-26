//! The requests that make an address space in GSP-RM and hand it our page tables for
//! the part the firmware manages, as nouveau's `r535_mmu_vaspace_new` (`r535/vmm.c`)
//! fills them; layouts from `nvrm/vmm.h` (RM 535.113.01).

use alloc::{vec, vec::Vec};
use core::fmt;

/// FERMI_VASPACE_A: the address-space class.
pub const FERMI_VASPACE_A: u32 = 0x90F1;
/// NV_VASPACE_ALLOCATION_INDEX_GPU_NEW: make a new GPU address space.
pub const NV_VASPACE_ALLOCATION_INDEX_GPU_NEW: u32 = 0;
/// NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED: BIT(3).
pub const NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED: u32 = 1 << 3;
pub const NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
pub const NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
/// The firmware's own part of the address space: 512 MiB from 4 GiB.
pub const SPLIT_VAS_SERVER_RM_MANAGED_VA_START: u64 = 0x1_0000_0000;
pub const SPLIT_VAS_SERVER_RM_MANAGED_VA_SIZE: u64 = 0x2000_0000;
/// GMMU_FMT_MAX_LEVELS: the length of the `levels` array.
pub const GMMU_FMT_MAX_LEVELS: usize = 6;
/// One `levels[]` entry, 24 bytes: physAddress@0, size@8, aperture@16, pageShift@20, padding.
pub const LEVEL_LEN: usize = 24;
/// NV_VASPACE_ALLOCATION_PARAMETERS, 48 bytes: index@0, flags@4, vaSize@8,
/// vaStartInternal@16, vaLimitInternal@24, bigPageSize@32, padding@36, vaBase@40.
pub const ALLOC_PARAMS_LEN: usize = 48;
/// NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS, 184 bytes: hSubDevice@0,
/// subDeviceId@4, pageSize@8, virtAddrLo@16, virtAddrHi@24, numLevelsToCopy@32,
/// padding@36, levels[6]@40.
pub const COPY_PDES_LEN: usize = 184;

/// One page-table level handed to the firmware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub phys_address: u64,
    pub size: u64,
    pub aperture: u32,
    pub page_shift: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooManyLevels { count: usize, max: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooManyLevels { count, max } => {
                write!(f, "{count} levels to copy, but the structure holds at most {max}")
            }
        }
    }
}

fn put(buf: &mut [u8], off: usize, bytes: &[u8]) {
    if let Some(s) = buf.get_mut(off..off + bytes.len()) {
        s.copy_from_slice(bytes);
    }
}

/// The allocation parameters as nouveau fills them: index GPU_NEW, and the
/// externally-owned flag only when `external`; the rest zero.
pub fn alloc_params(external: bool) -> Vec<u8> {
    let mut b = vec![0u8; ALLOC_PARAMS_LEN];
    put(&mut b, 0, &NV_VASPACE_ALLOCATION_INDEX_GPU_NEW.to_le_bytes());
    let flags = if external { NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED } else { 0 };
    put(&mut b, 4, &flags.to_le_bytes());
    b
}

/// The COPY_SERVER_RESERVED_PDES parameters (hSubDevice and subDeviceId 0, as nouveau).
pub fn copy_pdes_params(page_size: u64, virt_lo: u64, virt_hi: u64, levels: &[Level]) -> Result<Vec<u8>, Error> {
    if levels.len() > GMMU_FMT_MAX_LEVELS {
        return Err(Error::TooManyLevels { count: levels.len(), max: GMMU_FMT_MAX_LEVELS });
    }
    let mut b = vec![0u8; COPY_PDES_LEN];
    put(&mut b, 8, &page_size.to_le_bytes());
    put(&mut b, 16, &virt_lo.to_le_bytes());
    put(&mut b, 24, &virt_hi.to_le_bytes());
    put(&mut b, 32, &(levels.len() as u32).to_le_bytes());
    for (i, l) in levels.iter().enumerate() {
        let at = 40 + i * LEVEL_LEN;
        put(&mut b, at, &l.phys_address.to_le_bytes());
        put(&mut b, at + 8, &l.size.to_le_bytes());
        put(&mut b, at + 16, &l.aperture.to_le_bytes());
        put(&mut b, at + 20, &[l.page_shift]);
    }
    Ok(b)
}

/// The object handle VO gives its address space (our own choice).
pub fn handle() -> u32 {
    0x9000_0001
}
