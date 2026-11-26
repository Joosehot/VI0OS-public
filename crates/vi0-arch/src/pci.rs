//! PCI configuration space: finding devices, their BARs, and the GPU.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

pub trait ConfigSpace {
    fn read32(&mut self, bus: u8, device: u8, function: u8, offset: u8) -> u32;
}

/// Configuration space that can be written too (to measure a BAR).
pub trait ConfigSpaceMut: ConfigSpace {
    fn write32(&mut self, bus: u8, device: u8, function: u8, offset: u8, value: u32);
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

/// How many bytes the memory BAR in register `index` decodes (as for `bar`: a 64-bit
/// BAR is named by its first register, so a card has BAR0, BAR1 and BAR3).
/// The way every OS asks: all ones are written to the BAR, the address bits that stay
/// zero give the size, and the BAR gets its address back. The device's decoding is
/// off meanwhile, so that it does not answer at the address of all ones.
pub fn bar_size(cs: &mut impl ConfigSpaceMut, d: &PciDevice, index: usize) -> Option<u64> {
    let Some(Bar::Memory { is64, .. }) = bar(d, index) else { return None };
    let slot = index;
    let (b, v, f) = (d.bus, d.device, d.function);
    let at = |slot: usize| 0x10 + 4 * slot as u8;
    // The command register is the low half of register 4; the high half is status
    // bits that clear when a one is written, so zeroes go there.
    let command = cs.read32(b, v, f, 0x04) & 0xFFFF;
    cs.write32(b, v, f, 0x04, command & !0x3);
    cs.write32(b, v, f, at(slot), 0xFFFF_FFFF);
    let mut mask = (cs.read32(b, v, f, at(slot)) & !0xF) as u64 | 0xFFFF_FFFF_0000_0000;
    cs.write32(b, v, f, at(slot), d.bars[slot]);
    if is64 {
        cs.write32(b, v, f, at(slot + 1), 0xFFFF_FFFF);
        mask = mask & 0xFFFF_FFFF | (cs.read32(b, v, f, at(slot + 1)) as u64) << 32;
        cs.write32(b, v, f, at(slot + 1), d.bars[slot + 1]);
    }
    cs.write32(b, v, f, 0x04, command);
    let size = (!mask).wrapping_add(1);
    (mask & 0xFFFF_FFF0 != 0 || is64 && mask >> 32 != 0).then_some(size).filter(|s| *s != 0)
}

pub fn is_display(d: &PciDevice) -> bool {
    d.class == 0x03
}

pub fn vendor_name(vendor: u16) -> &'static str {
    match vendor {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x1234 => "QEMU",
        0x1AF4 | 0x1B36 => "Red Hat (QEMU)",
        0x1043 => "ASUS",
        0x10EC => "Realtek",
        0x144D => "Samsung",
        _ => "",
    }
}

pub fn is_nvidia_gpu(d: &PciDevice) -> bool {
    d.vendor == 0x10DE && d.class == 0x03
}

pub fn is_nvme(d: &PciDevice) -> bool {
    d.class == 0x01 && d.subclass == 0x08 && d.prog_if == 0x02
}

pub fn class_name(class: u8, subclass: u8) -> &'static str {
    match (class, subclass) {
        (0x01, 0x01) => "IDE controller",
        (0x01, 0x06) => "SATA controller",
        (0x01, 0x08) => "NVMe controller",
        (0x02, 0x00) => "Ethernet controller",
        (0x03, 0x00) => "VGA controller",
        (0x03, 0x02) => "3D controller",
        (0x03, _) => "Display controller",
        (0x04, 0x03) => "Audio device",
        (0x06, 0x01) => "ISA bridge",
        (0x0C, 0x05) => "SMBus controller",
        (0x06, 0x00) => "Host bridge",
        (0x06, 0x04) => "PCI bridge",
        (0x0C, 0x03) => "USB controller",
        _ => "Unknown device",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One device at 1:0.0 whose BARs behave like real ones: the low bits of a
    /// BAR's size cannot be set.
    struct Card {
        regs: [u32; 16],
        /// Bytes each of the six BAR registers decodes (0: not there; the upper half of a 64-bit BAR: its own mask).
        masks: [u32; 6],
        writes_while_decoding: usize,
    }

    impl ConfigSpace for Card {
        fn read32(&mut self, bus: u8, device: u8, function: u8, offset: u8) -> u32 {
            if (bus, device, function) != (1, 0, 0) {
                return 0xFFFF_FFFF;
            }
            self.regs[offset as usize / 4]
        }
    }

    impl ConfigSpaceMut for Card {
        fn write32(&mut self, _: u8, _: u8, _: u8, offset: u8, value: u32) {
            let r = offset as usize / 4;
            if (4..10).contains(&r) {
                if self.regs[1] & 2 != 0 {
                    self.writes_while_decoding += 1;
                }
                let keep = self.regs[r] & 0xF;
                self.regs[r] = value & self.masks[r - 4] | if self.masks[r - 4] & 0xF == 0 { keep } else { 0 };
            } else if r == 1 {
                // Only the command half takes what is written; zeroes leave the status bits alone.
                self.regs[1] = self.regs[1] & 0xFFFF_0000 | value & 0xFFFF;
            } else {
                self.regs[r] = value;
            }
        }
    }

    /// An RTX 4070 as this machine reports it (10DE:2786), with the usual three
    /// memory BARs: 16 MiB of registers, 256 MiB and 32 MiB windows, both 64-bit.
    fn rtx4070() -> Card {
        let mut regs = [0u32; 16];
        regs[0] = 0x2786_10DE;
        regs[1] = 0x0010_0007;
        regs[2] = 0x0300_00A1;
        regs[4] = 0xF000_0000;
        regs[5] = 0xD000_000C;
        regs[6] = 0x0000_0080;
        regs[7] = 0xE000_000C;
        regs[8] = 0x0000_0080;
        regs[9] = 0x0000_E001;
        let masks = [0xFF00_0000, 0xF000_0000, 0xFFFF_FFFF, 0xFE00_0000, 0xFFFF_FFFF, 0xFFFF_FF80];
        Card { regs, masks, writes_while_decoding: 0 }
    }

    #[test]
    fn finds_the_card_and_its_bars() {
        let mut card = rtx4070();
        let found = enumerate(&mut card);
        assert_eq!(found.len(), 1);
        let d = &found[0];
        assert!(is_nvidia_gpu(d) && is_display(d));
        assert_eq!((vendor_name(d.vendor), d.device_id, class_name(d.class, d.subclass)), ("NVIDIA", 0x2786, "VGA controller"));
        assert_eq!(bar(d, 0), Some(Bar::Memory { address: 0xF000_0000, prefetchable: false, is64: false }));
        assert_eq!(bar(d, 1), Some(Bar::Memory { address: 0x80_D000_0000, prefetchable: true, is64: true }));
        assert_eq!(bar(d, 3), Some(Bar::Memory { address: 0x80_E000_0000, prefetchable: true, is64: true }));
        assert_eq!(bar(d, 5), Some(Bar::Io { port: 0xE000 }));
        // Register 2 is the upper half of BAR1, not a BAR.
        assert_eq!(bar(d, 2), None);
    }

    #[test]
    fn measures_bars_and_puts_everything_back() {
        let mut card = rtx4070();
        let d = enumerate(&mut card).remove(0);
        let before = card.regs;
        assert_eq!(bar_size(&mut card, &d, 0), Some(16 << 20));
        assert_eq!(bar_size(&mut card, &d, 1), Some(256 << 20));
        assert_eq!(bar_size(&mut card, &d, 3), Some(32 << 20));
        // An I/O BAR and the upper half of a 64-bit BAR have no memory size.
        assert_eq!((bar_size(&mut card, &d, 5), bar_size(&mut card, &d, 2)), (None, None));
        assert_eq!(card.regs, before);
        assert_eq!(card.writes_while_decoding, 0);
    }
}
