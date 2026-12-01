// Portions adapted from Mesa NAK qmd.rs, Copyright (c) 2024 Collabora, Ltd., MIT (https://gitlab.freedesktop.org/mesa/mesa). See THIRD_PARTY_NOTICES.md.
//! The compute launch descriptor (QMD version 03_00), as nak_fill_qmd and the
//! QMDV03_00 implementation in NAK's qmd.rs fill it from the NVC6C0_QMDV03_00
//! `MW(hi:lo)` field definitions of clc6c0qmd.h.

use alloc::vec::Vec;
use core::fmt;

/// nak_qmd_size_B for AMPERE_COMPUTE_A up to Hopper: size_of::<Qmd3_0>(), 64 u32 words.
pub const QMD_BYTES: usize = 256;

/// The SM shared memory configurations in KiB (dev.sm_smem_sizes_kB) used by
/// gv100_pick_smem_size_kb. Not in the given sources: assumed for AD104 (SM 8.9).
pub const SMEM_SIZES_KB: [u32; 6] = [0, 8, 16, 32, 64, 100];

/// dev.max_smem_per_wg_kB, the most shared memory one workgroup may ask for,
/// which fill_qmd asserts against. Not in the given sources: assumed 99 for Ada
/// (SM 8.9). A different quantity from the largest SM configuration in SMEM_SIZES_KB.
pub const MAX_SMEM_PER_WG_KB: u32 = 99;

/// Fallback for info.max_warps_per_sm when Launch::max_warps_per_sm is 0: the
/// assumed hardware maximum for Ada (SM 8.9), not in the given sources. Only
/// valid for kernels with few registers; NAK lowers the per-shader value as
/// register use grows.
pub const MAX_WARPS_PER_SM: u32 = 48;

/// The inputs of one compute launch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Launch {
    /// Where the kernel's code starts, in the channel's address space.
    pub program_address: u64,
    /// Blocks of threads in each dimension.
    pub grid: [u32; 3],
    /// Threads in a block in each dimension.
    pub block: [u32; 3],
    /// General registers the kernel uses.
    pub registers: u32,
    pub shared_bytes: u32,
    /// Block barriers the kernel uses (qmd.rs set_barrier_count; NAK gives 1 to a kernel with a control barrier, 0 else).
    pub barriers: u8,
    /// Thread-local memory, the slm size.
    pub local_bytes: u32,
    pub call_return_stack_bytes: u32,
    /// (index, address, size).
    pub constant_buffers: Vec<(u32, u64, u32)>,
    /// info.max_warps_per_sm, the per-shader value NAK derives from the kernel's
    /// register use. 0 means unknown: MAX_WARPS_PER_SM is used instead.
    pub max_warps_per_sm: u32,
}

/// What did not fit the descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Field { name: &'static str, value: u64, bits: u32 },
    Unaligned { name: &'static str, value: u64, align: u64 },
    CallReturnStack { bytes: u32 },
    SharedMemory { bytes: u32, max: u32 },
    ConstantBufferIndex { index: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Field { name, value, bits } => write!(f, "{name} value {value} does not fit {bits} bits"),
            Error::Unaligned { name, value, align } => {
                write!(f, "{name} value {value:#x} is not a multiple of {align}")
            }
            Error::CallReturnStack { bytes } => write!(
                f,
                "call return stack size {bytes} bytes: QMD 03_00 has no CRS field, the size must be 0"
            ),
            Error::SharedMemory { bytes, max } => {
                write!(f, "shared memory size {bytes} bytes is above the maximum of {max} bytes")
            }
            Error::ConstantBufferIndex { index } => {
                write!(f, "constant buffer index {index} does not fit: at most 7")
            }
        }
    }
}

/// Reads bits hi..lo as MW(hi:lo) numbers them: bit n is bit n%32 of the
/// little-endian u32 word n/32. None if hi < lo, the field is 64 bits or wider,
/// or hi lies beyond the bytes.
pub fn field(qmd: &[u8], hi: u32, lo: u32) -> Option<u64> {
    if hi < lo || hi - lo >= 64 || (hi / 32 + 1) as usize * 4 > qmd.len() {
        return None;
    }
    let mut v = 0u64;
    for (i, bit) in (lo..=hi).enumerate() {
        let w = (bit / 32) as usize * 4;
        let word = u32::from_le_bytes([qmd[w], qmd[w + 1], qmd[w + 2], qmd[w + 3]]);
        v |= u64::from((word >> (bit % 32)) & 1) << i;
    }
    Some(v)
}

/// Writes `v` into MW(hi:lo) of the descriptor words, replacing what was there
/// as set_field does, or names the field it does not fit.
fn put(q: &mut [u32; 64], name: &'static str, hi: u32, lo: u32, v: u64) -> Result<(), Error> {
    let bits = hi - lo + 1;
    if bits < 64 && v >> bits != 0 {
        return Err(Error::Field { name, value: v, bits });
    }
    for b in 0..bits {
        let n = (lo + b) as usize;
        q[n / 32] &= !(1 << (n % 32));
        if v >> b & 1 == 1 {
            q[n / 32] |= 1 << (n % 32);
        }
    }
    Ok(())
}

/// gv100_pick_smem_size_kb over SMEM_SIZES_KB (the AD104 list is assumed, not given by the sources).
fn pick_smem_kb(size: u32, workgroups: u32) -> Result<u32, Error> {
    let highest = SMEM_SIZES_KB[SMEM_SIZES_KB.len() - 1];
    let wg = workgroups.min(highest * 1024 / size.max(1));
    if wg == 0 {
        return Err(Error::SharedMemory { bytes: size, max: highest * 1024 });
    }
    let need = u64::from(size) * u64::from(wg);
    Ok(*SMEM_SIZES_KB.iter().find(|&&k| u64::from(k) * 1024 >= need).unwrap_or(&highest))
}

/// nak_fill_qmd for QMDV03_00 (qmd.rs Qmd3_0 + fill_qmd), fields from clc6c0qmd.h.
pub fn build(launch: &Launch) -> Result<alloc::vec::Vec<u8>, Error> {
    let mut q = [0u32; 64];
    // qmd_init!, then SM_GLOBAL_CACHING_ENABLE.
    put(&mut q, "QMD_MAJOR_VERSION", 583, 580, 3)?;
    put(&mut q, "QMD_VERSION", 579, 576, 0)?;
    put(&mut q, "API_VISIBLE_CALL_LIMIT", 378, 378, 1)?;
    put(&mut q, "SM_GLOBAL_CACHING_ENABLE", 134, 134, 1)?;
    // set_barrier_count.
    put(&mut q, "BARRIER_COUNT", 767, 763, launch.barriers.into())?;
    let [gx, gy, gz] = launch.grid;
    put(&mut q, "CTA_RASTER_WIDTH", 415, 384, gx.into())?;
    put(&mut q, "CTA_RASTER_HEIGHT", 431, 416, gy.into())?;
    put(&mut q, "CTA_RASTER_DEPTH", 463, 448, gz.into())?;
    let [bx, by, bz] = launch.block;
    put(&mut q, "CTA_THREAD_DIMENSION0", 607, 592, bx.into())?;
    put(&mut q, "CTA_THREAD_DIMENSION1", 623, 608, by.into())?;
    put(&mut q, "CTA_THREAD_DIMENSION2", 639, 624, bz.into())?;
    // qmd_impl_set_prog_addr_64 with no shift.
    let pa = launch.program_address;
    put(&mut q, "PROGRAM_ADDRESS_LOWER", 1567, 1536, pa & 0xFFFF_FFFF)?;
    put(&mut q, "PROGRAM_ADDRESS_UPPER", 1584, 1568, pa >> 32)?;
    // set_register_count takes a u8: no bias, no minimum.
    if launch.registers > 0xFF {
        return Err(Error::Field { name: "REGISTER_COUNT_V", value: launch.registers.into(), bits: 8 });
    }
    put(&mut q, "REGISTER_COUNT_V", 656, 648, launch.registers.into())?;
    // Qmd3_0::set_crs_size asserts zero.
    if launch.call_return_stack_bytes != 0 {
        return Err(Error::CallReturnStack { bytes: launch.call_return_stack_bytes });
    }
    // qmd_impl_set_slm_size: round to 0x10, HIGH = 0.
    let slm = u64::from(launch.local_bytes).next_multiple_of(0x10);
    put(&mut q, "SHADER_LOCAL_MEMORY_HIGH_SIZE", 1623, 1600, 0)?;
    put(&mut q, "SHADER_LOCAL_MEMORY_LOW_SIZE", 759, 736, slm)?;
    // fill_qmd: assert!(smem_size <= dev.max_smem_per_wg_kB * 1024).
    let wg_max = MAX_SMEM_PER_WG_KB * 1024;
    if launch.shared_bytes > wg_max {
        return Err(Error::SharedMemory { bytes: launch.shared_bytes, max: wg_max });
    }
    // qmd_impl_set_smem_size_bounded.
    let smem = launch.shared_bytes.next_multiple_of(0x100);
    put(&mut q, "SHARED_MEMORY_SIZE", 561, 544, smem.into())?;
    let threads = u64::from(bx) * u64::from(by) * u64::from(bz);
    let warps = threads.div_ceil(32).max(1);
    let max_warps = if launch.max_warps_per_sm == 0 { MAX_WARPS_PER_SM } else { launch.max_warps_per_sm };
    let per_sm = (u64::from(max_warps) / warps) as u32;
    let hw = |kb: u32| u64::from(kb / 4 + 1);
    // gv100_get_hw_smem_sizes: max is smem_sizes.last().
    let max_kb = SMEM_SIZES_KB[SMEM_SIZES_KB.len() - 1];
    put(&mut q, "MIN_SM_CONFIG_SHARED_MEM_SIZE", 567, 562, hw(pick_smem_kb(smem, 1)?))?;
    put(&mut q, "MAX_SM_CONFIG_SHARED_MEM_SIZE", 574, 569, hw(max_kb))?;
    put(&mut q, "TARGET_SM_CONFIG_SHARED_MEM_SIZE", 662, 657, hw(pick_smem_kb(smem, per_sm)?))?;
    // qmd_impl_set_cbuf (address NONE, size SHIFTED4); size 0 is skipped as in fill_qmd.
    for &(i, addr, size) in &launch.constant_buffers {
        if size == 0 {
            continue;
        }
        if i >= 8 {
            return Err(Error::ConstantBufferIndex { index: i });
        }
        if size % 16 != 0 {
            return Err(Error::Unaligned { name: "CONSTANT_BUFFER_SIZE", value: size.into(), align: 16 });
        }
        let o = i * 64;
        put(&mut q, "CONSTANT_BUFFER_ADDR_LOWER", 1055 + o, 1024 + o, addr & 0xFFFF_FFFF)?;
        put(&mut q, "CONSTANT_BUFFER_ADDR_UPPER", 1072 + o, 1056 + o, addr >> 32)?;
        put(&mut q, "CONSTANT_BUFFER_SIZE_SHIFTED4", 1087 + o, 1075 + o, u64::from(size >> 4))?;
        put(&mut q, "CONSTANT_BUFFER_VALID", 640 + i, 640 + i, 1)?;
    }
    Ok(q.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// The main fields read back, one plain line each.
pub fn describe(qmd: &[u8]) -> alloc::vec::Vec<alloc::string::String> {
    use alloc::format;
    if qmd.len() < QMD_BYTES {
        return alloc::vec![format!("descriptor is {} bytes, a QMD 03_00 is {}", qmd.len(), QMD_BYTES)];
    }
    let f = |hi, lo| field(qmd, hi, lo).unwrap_or(0);
    let mut out = alloc::vec![
        format!("QMD version {}.{}", f(583, 580), f(579, 576)),
        format!("program address {:#x}", f(1584, 1568) << 32 | f(1567, 1536)),
        format!("grid {} x {} x {}", f(415, 384), f(431, 416), f(463, 448)),
        format!("block {} x {} x {}", f(607, 592), f(623, 608), f(639, 624)),
        format!("registers {}", f(656, 648)),
        format!("shared memory {} bytes (sm config min {} target {} max {})", f(561, 544), f(567, 562), f(662, 657), f(574, 569)),
        format!("local memory {} bytes per thread", f(759, 736)),
    ];
    for i in 0..8 {
        if f(640 + i, 640 + i) == 1 {
            let o = i * 64;
            out.push(format!(
                "constant buffer {} at {:#x}, {} bytes",
                i,
                f(1072 + o, 1056 + o) << 32 | f(1055 + o, 1024 + o),
                f(1087 + o, 1075 + o) << 4
            ));
        }
    }
    out
}
