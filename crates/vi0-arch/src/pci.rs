//! PCI configuration space: finding devices, their BARs, and the GPU.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

pub trait ConfigSpace {
    fn read32(&mut self, bus: u8, device: u8, function: u8, offset: u8) -> u32;
}

pub fn config_address(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    0x8000_0000
        | (bus as u32) << 16
        | ((device as u32) & 0x1F) << 11
        | ((function as u32) & 0x7) << 8
        | (offset as u32) & 0xFC
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PciDevice {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub vendor: u16,
    pub device_id: u16,
    pub class: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub header_type: u8,
    pub bars: [u32; 6],
}

fn read_device(cs: &mut impl ConfigSpace, bus: u8, device: u8, function: u8) -> Option<PciDevice> {
    let r0 = cs.read32(bus, device, function, 0);
    let vendor = (r0 & 0xFFFF) as u16;
    if vendor == 0xFFFF {
        return None;
    }
    let r8 = cs.read32(bus, device, function, 8);
    let header_type = (cs.read32(bus, device, function, 0x0C) >> 16) as u8;
    let mut bars = [0u32; 6];
    if header_type & 0x7F == 0 {
        for (i, b) in bars.iter_mut().enumerate() {
            *b = cs.read32(bus, device, function, 0x10 + 4 * i as u8);
        }
    }
    Some(PciDevice {
        bus,
        device,
        function,
        vendor,
        device_id: (r0 >> 16) as u16,
        class: (r8 >> 24) as u8,
        subclass: (r8 >> 16) as u8,
        prog_if: (r8 >> 8) as u8,
        header_type,
        bars,
    })
}

pub fn enumerate(cs: &mut impl ConfigSpace) -> Vec<PciDevice> {
    let mut out = Vec::new();
    for bus in 0..=255u8 {
        for device in 0..32u8 {
            if let Some(f0) = read_device(cs, bus, device, 0) {
                let multi = f0.header_type & 0x80 != 0;
                out.push(f0);
                if multi {
                    for function in 1..8u8 {
                        if let Some(d) = read_device(cs, bus, device, function) {
                            out.push(d);
                        }
                    }
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar {
    Memory { address: u64, prefetchable: bool, is64: bool },
    Io { port: u32 },
}

fn is64_raw(raw: u32) -> bool {
    raw != 0 && raw & 1 == 0 && (raw >> 1) & 3 == 2
}

pub fn bar(d: &PciDevice, index: usize) -> Option<Bar> {
    let mut i = 0;
    while i < 6 {
        let raw = d.bars[i];
        if i == index {
            if raw == 0 {
                return None;
            }
            if raw & 1 != 0 {
                return Some(Bar::Io { port: raw & !3 });
            }
            let is64 = is64_raw(raw);
            let mut address = (raw & !0xF) as u64;
            if is64 {
                if i == 5 {
                    return None;
                }
                address |= (d.bars[i + 1] as u64) << 32;
            }
            return Some(Bar::Memory { address, prefetchable: raw & 8 != 0, is64 });
        }
        i += if is64_raw(raw) { 2 } else { 1 };
    }
    None
}

pub fn is_nvidia_gpu(d: &PciDevice) -> bool {
    d.vendor == 0x10DE && d.class == 0x03
}

pub fn is_nvme(d: &PciDevice) -> bool {
    d.class == 0x01 && d.subclass == 0x08 && d.prog_if == 0x02
}

pub fn class_name(class: u8, subclass: u8) -> &'static str {
    match (class, subclass) {
        (0x01, 0x08) => "NVMe controller",
        (0x02, 0x00) => "Ethernet controller",
        (0x03, 0x00) => "VGA controller",
        (0x03, 0x02) => "3D controller",
        (0x06, 0x00) => "Host bridge",
        (0x06, 0x04) => "PCI bridge",
        (0x0C, 0x03) => "USB controller",
        _ => "Unknown device",
    }
}
