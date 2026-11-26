//! GET_GSP_STATIC_INFO: nouveau's `r535_gsp_get_static_info` (gsp.c) sends a zeroed
//! `GspStaticConfigInfo` (nvrm/gsp.h, firmware 535.113.01) and reads the filled one back.
//!
//! `GspStaticConfigInfo`, 2168 bytes (offset/size, C layout on x86-64):
//! grCapsBits 0/23, pad 23/1, gidInfo 24/268, gpcInfo 292/4, tpcInfo[32] 296/256,
//! zcullInfo[32] 552/256, SKUInfo 808/32, fbRegionInfoParams 840/776, computeBranding 1616/4,
//! pad 1620/4, sriovCaps 1624/72, sriovMaxGfid 1696/4, engineCaps[2] 1700/8, SM_info 1708/36,
//! poisonFuseEnabled 1744/1, pad 1745/7, fb_length 1752/8, fbio_mask 1760/4, fb_bus_width 1764/4,
//! fb_ram_type 1768/4, fbp_mask 1772/4, l2_cache_size 1776/4, gfxpBufferSize[5] 1780/20,
//! gfxpBufferAlignment[5] 1800/20, gpuNameString 1820/64, gpuShortNameString 1884/64,
//! gpuNameString_Unicode 1948/128, twelve NvBool 2076/12, bar1PdeBase 2088/8, bar2PdeBase 2096/8,
//! bVbiosValid 2104/1, pad 2105/3, vbiosSubVendor 2108/4, vbiosSubDevice 2112/4,
//! three NvBool 2116/3, pad 2119/1, displaylessMaxHeads 2120/8, displaylessMaxResolution 2128/12,
//! pad 2140/4, displaylessMaxPixels 2144/8, hInternalClient 2152/4, hInternalDevice 2156/4,
//! hInternalSubdevice 2160/4, three NvBool 2164/3, pad 2167/1.
//! `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS`, 776 bytes: numFBRegions 0/4, pad 4/4,
//! fbRegion[16] 8/768. Each `NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO`, 48 bytes:
//! base 0/8, limit 8/8, reserved 16/8, performance 24/4, supportCompressed 28/1,
//! supportISO 29/1, bProtected 30/1, blackList 31/17.

use alloc::{format, string::String, vec, vec::Vec};
use core::fmt;

pub const STATIC_INFO_LEN: usize = 2168;
pub const MAX_FB_REGIONS: usize = 16;
pub const FB_REGION_COUNT_OFFSET: usize = 840;
pub const FB_REGIONS_OFFSET: usize = 848;
pub const FB_REGION_LEN: usize = 48;
pub const GPU_NAME_OFFSET: usize = 1820;
pub const GPU_NAME_LEN: usize = 64;
pub const BAR1_PDE_BASE_OFFSET: usize = 2088;
pub const BAR2_PDE_BASE_OFFSET: usize = 2096;
pub const INTERNAL_CLIENT_OFFSET: usize = 2152;
pub const INTERNAL_DEVICE_OFFSET: usize = 2156;
pub const INTERNAL_SUBDEVICE_OFFSET: usize = 2160;

/// One `NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO` (48 bytes), the fields nouveau reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FbRegion {
    pub base: u64,
    pub limit: u64,
    pub reserved: u64,
    pub performance: u32,
    pub compressible: bool,
    pub iso: bool,
    pub protected: bool,
}

impl FbRegion {
    /// `(limit + 1) - base`, as nouveau computes it.
    pub fn size(&self) -> u64 {
        self.limit.wrapping_add(1).wrapping_sub(self.base)
    }
    /// Neither reserved nor protected (nouveau's `last_usable` rule).
    pub fn usable(&self) -> bool {
        self.reserved == 0 && !self.protected
    }
    /// Usable, compressible and ISO: nouveau takes it into `gsp->fb.region`.
    pub fn driver_heap(&self) -> bool {
        self.usable() && self.compressible && self.iso
    }
}

/// What `r535_gsp_get_static_info` takes from `GspStaticConfigInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticInfo {
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub fb_regions: Vec<FbRegion>,
    pub gpu_name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { len: usize, need: usize },
    TooManyRegions { count: u32, max: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooShort { len, need } => {
                write!(f, "the static info reply is {len} bytes, shorter than the {need}-byte GspStaticConfigInfo")
            }
            Error::TooManyRegions { count, max } => {
                write!(f, "the static info lists {count} FB regions, more than the {max} the array holds")
            }
        }
    }
}

fn u8_at(b: &[u8], o: usize) -> Option<u8> {
    b.get(o).copied()
}
fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o.checked_add(4)?)?.try_into().ok()?))
}
fn u64_at(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o.checked_add(8)?)?.try_into().ok()?))
}

/// The request: STATIC_INFO_LEN zero bytes.
pub fn request() -> Vec<u8> {
    vec![0u8; STATIC_INFO_LEN]
}

fn region(b: &[u8], o: usize) -> Option<FbRegion> {
    Some(FbRegion {
        base: u64_at(b, o)?,
        limit: u64_at(b, o + 8)?,
        reserved: u64_at(b, o + 16)?,
        performance: u32_at(b, o + 24)?,
        compressible: u8_at(b, o + 28)? != 0,
        iso: u8_at(b, o + 29)? != 0,
        protected: u8_at(b, o + 30)? != 0,
    })
}

/// Reads the filled `GspStaticConfigInfo` back.
pub fn parse(bytes: &[u8]) -> Result<StaticInfo, Error> {
    let short = Error::TooShort { len: bytes.len(), need: STATIC_INFO_LEN };
    if bytes.len() < STATIC_INFO_LEN {
        return Err(short);
    }
    let count = u32_at(bytes, FB_REGION_COUNT_OFFSET).ok_or(short)?;
    if count as usize > MAX_FB_REGIONS {
        return Err(Error::TooManyRegions { count, max: MAX_FB_REGIONS });
    }
    let fb_regions = (0..count as usize)
        .map(|i| region(bytes, FB_REGIONS_OFFSET + i * FB_REGION_LEN))
        .collect::<Option<Vec<_>>>()
        .ok_or(short)?;
    let name = bytes.get(GPU_NAME_OFFSET..GPU_NAME_OFFSET + GPU_NAME_LEN).ok_or(short)?;
    let gpu_name = name
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| if (0x20..0x7F).contains(&c) { c as char } else { '?' })
        .collect();
    Ok(StaticInfo {
        internal_client: u32_at(bytes, INTERNAL_CLIENT_OFFSET).ok_or(short)?,
        internal_device: u32_at(bytes, INTERNAL_DEVICE_OFFSET).ok_or(short)?,
        internal_subdevice: u32_at(bytes, INTERNAL_SUBDEVICE_OFFSET).ok_or(short)?,
        bar1_pde_base: u64_at(bytes, BAR1_PDE_BASE_OFFSET).ok_or(short)?,
        bar2_pde_base: u64_at(bytes, BAR2_PDE_BASE_OFFSET).ok_or(short)?,
        fb_regions,
        gpu_name,
    })
}

/// Plain log lines: handles, PDE bases, name, and each region with nouveau's verdict.
pub fn describe(info: &StaticInfo) -> Vec<String> {
    let mut v = vec![
        format!(
            "internal client {:#010x} device {:#010x} subdevice {:#010x}",
            info.internal_client, info.internal_device, info.internal_subdevice
        ),
        format!("BAR1 PDE base {:#x}, BAR2 PDE base {:#x}", info.bar1_pde_base, info.bar2_pde_base),
    ];
    if !info.gpu_name.is_empty() {
        v.push(format!("GPU name: {}", info.gpu_name));
    }
    for (i, r) in info.fb_regions.iter().enumerate() {
        let use_ = if r.driver_heap() {
            "driver heap"
        } else if r.usable() {
            "usable"
        } else if r.protected {
            "protected"
        } else {
            "reserved"
        };
        v.push(format!(
            "fb region {i}: {:#x}-{:#x} {} MiB perf {:#x} comp {} iso {} prot {}: {use_}",
            r.base,
            r.limit,
            r.size() >> 20,
            r.performance,
            r.compressible as u8,
            r.iso as u8,
            r.protected as u8
        ));
    }
    v
}
