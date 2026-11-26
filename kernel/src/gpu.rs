//! The graphics devices: what the kernel can tell of them, and the NVIDIA card's
//! registers. There is no driver yet. Everything here only looks, with two
//! exceptions that are said where they happen: a card whose memory windows the
//! firmware left switched off is switched on, and a hidden ROM is shown while it is read.
use crate::hw;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use vi0_arch::nvidia::{self, Mmio};
use vi0_arch::pci::{self, Bar, ConfigSpace, ConfigSpaceMut, PciDevice};

/// "16 MiB"
pub fn size(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 30 && b % (1 << 30) == 0 => format!("{} GiB", b >> 30),
        b if b >= 1 << 20 => format!("{} MiB", b >> 20),
        b if b >= 1 << 10 => format!("{} KiB", b >> 10),
        b => format!("{b} bytes"),
    }
}

/// What a device is called: the card's name where VO knows it, or its maker and kind.
pub fn device_name(d: &PciDevice) -> String {
    if let (nvidia::VENDOR, Some(card)) = (d.vendor, nvidia::card_name(d.device_id)) {
        return format!("NVIDIA {card}");
    }
    match pci::vendor_name(d.vendor) {
        "" => pci::class_name(d.class, d.subclass).into(),
        maker => format!("{maker} {}", pci::class_name(d.class, d.subclass)),
    }
}

/// A kernel built with VI0_PRETEND_NVIDIA set takes QEMU's display card for the NVIDIA
/// card. Only tools/qemu_test.py builds one: QEMU has no NVIDIA card, and this way the
/// code that reads the card's state and ROM and saves them still runs before it meets
/// the real card. That card's BAR0 is plain memory, so the reads find no ROM.
const PRETEND: bool = option_env!("VI0_PRETEND_NVIDIA").is_some();

/// The NVIDIA card among the devices.
pub fn nvidia_card(devices: &[PciDevice]) -> Option<&PciDevice> {
    devices.iter().find(|d| (d.vendor == nvidia::VENDOR || PRETEND && d.vendor == 0x1234) && pci::is_display(d))
}

/// The NVIDIA card's registers (BAR0), every page of them checked to be mapped.
pub struct Registers {
    base: u64,
    len: u64,
    /// The card's memory windows were switched off, and this switched them on.
    pub switched_on: bool,
}

impl Registers {
    /// Says why not, in a sentence, when the registers cannot be reached.
    pub fn of(d: &PciDevice) -> Result<Registers, String> {
        let Some(Bar::Memory { address, .. }) = pci::bar(d, 0) else {
            return Err("The card shows no BAR0, where its registers should be.".into());
        };
        if address == 0 {
            return Err("The firmware gave the card's registers no address.".into());
        }
        let len = pci::bar_size(&mut hw::Config, d, 0).unwrap_or(0);
        if len == 0 || !hw::mapped(address, len) {
            return Err(format!("Its registers at {address:#x} are not mapped by the page tables in use, so they were not read."));
        }
        // The command register: bit 1 lets the card answer at its memory windows.
        let command = hw::Config.read32(d.bus, d.device, d.function, 0x04);
        let switched_on = command & 2 == 0;
        if switched_on {
            hw::Config.write32(d.bus, d.device, d.function, 0x04, command & 0xFFFF | 2);
        }
        Ok(Registers { base: address, len, switched_on })
    }
}

impl Mmio for Registers {
    fn read32(&mut self, offset: u32) -> u32 {
        if offset as u64 + 4 > self.len {
            return 0xFFFF_FFFF;
        }
        // SAFETY: inside BAR0, which `of` found mapped.
        unsafe { ((self.base + offset as u64) as *const u32).read_volatile() }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        if offset as u64 + 4 <= self.len {
            // SAFETY: as for `read32`.
            unsafe { ((self.base + offset as u64) as *mut u32).write_volatile(value) };
        }
    }
}

/// The graphics devices: where they are, their memory windows, and for the ones VO
/// knows a register read from the device itself. This is what `gpu` prints.
pub fn describe(devices: &[PciDevice]) -> String {
    let shown: Vec<&PciDevice> = devices.iter().filter(|d| pci::is_display(d)).collect();
    if shown.is_empty() {
        return "No display or GPU device on the PCI bus.\n".into();
    }
    let mut out = String::new();
    for d in shown {
        out += &format!("{} ({:04x}:{:04x}) at {:02x}:{:02x}.{}\n", device_name(d), d.vendor, d.device_id, d.bus, d.device, d.function);
        for i in 0..6 {
            match pci::bar(d, i) {
                Some(Bar::Memory { address, prefetchable, is64 }) => {
                    let len = pci::bar_size(&mut hw::Config, d, i);
                    let bytes = len.map_or(String::from("size unknown"), size);
                    let kind = if prefetchable { ", prefetchable" } else { "" };
                    let purpose = match (d.vendor, nvidia::bar_purpose(i)) {
                        (nvidia::VENDOR, p) if !p.is_empty() => format!(": {p}"),
                        _ => String::new(),
                    };
                    // Its first and last page: enough to tell a window the firmware left out.
                    let last = address + len.unwrap_or(1).max(1) - 1;
                    let reach = if hw::mapped(address, 1) && hw::mapped(last, 1) { "" } else { " (not mapped)" };
                    out += &format!("  BAR{i}  {bytes} at {address:#x}, {}-bit{kind}{purpose}{reach}\n", if is64 { 64 } else { 32 });
                }
                Some(Bar::Io { port }) => out += &format!("  BAR{i}  I/O ports from {port:#x}\n"),
                None => {}
            }
        }
        if d.vendor == nvidia::VENDOR {
            out += &chip(d);
        } else if (d.vendor, d.device_id) == (0x1234, 0x1111) {
            // QEMU's standard VGA: BAR2 holds the Bochs display registers from 0x500, the id first.
            let id = match pci::bar(d, 2) {
                Some(Bar::Memory { address, .. }) => hw::read16(address + 0x500),
                _ => None,
            };
            out += &match id {
                Some(id) => format!("  QEMU's emulated display card. Its display interface answers with id {id:#06x}.\n"),
                None => String::from("  QEMU's emulated display card. Its registers are not mapped, so they were not read.\n"),
            };
        }
    }
    out + "No GPU driver in this build yet: nothing here can run a model.\n"
}

/// Who the NVIDIA chip says it is.
fn chip(d: &PciDevice) -> String {
    let mut io = match Registers::of(d) {
        Ok(io) => io,
        Err(why) => return format!("  {why}\n"),
    };
    let boot0 = io.read32(nvidia::BOOT_0 as u32);
    let Some(chip) = nvidia::chip(boot0) else {
        return format!("  Its first register reads {boot0:#010x}: the card does not answer.\n");
    };
    let name = chip.name().map_or(format!("chipset {:#x}", chip.chipset), String::from);
    let mut out = format!("  chip  {name} ({}), revision {:02X}; its first register reads {boot0:#010x}\n", chip.family(), chip.revision);
    if chip.needs_firmware() {
        out += "  This chip does nothing until NVIDIA's signed GSP firmware runs on it, and VO cannot load that yet (docs/GPU.md).\n";
    }
    out
}

/// How far the NVIDIA card has come in starting itself: the registers of
/// `nvidia::STATE` and the firmware-version fuses, as read. For the boot report.
pub fn state(d: &PciDevice) -> String {
    let mut io = match Registers::of(d) {
        Ok(io) => io,
        Err(why) => return format!("  {why}\n"),
    };
    let mut out = String::new();
    if io.switched_on {
        out += "  The card's memory windows were switched off in its PCI command register; VO switched them on.\n";
    }
    for (at, name, tells) in nvidia::STATE {
        let value = io.read32(*at);
        let tells = if tells.is_empty() { String::new() } else { format!("   ({tells})") };
        out += &format!("  {at:#08x}  {value:#010x}  {name}{tells}\n");
    }
    for (at, name) in [(nvidia::FUSE_GSP_VERSIONS, "GSP"), (nvidia::FUSE_SEC2_VERSIONS, "SEC2")] {
        let values: Vec<String> = (0..nvidia::FUSE_COUNT).map(|i| format!("{:x}", io.read32(at + 4 * i))).collect();
        out += &format!("  {at:#08x}  fuses, {name} firmware versions 1..16: {}\n", values.join(" "));
    }
    let done = nvidia::gfw_boot_done(io.read32(nvidia::GFW_BOOT));
    out += if done { "  The card's own start-up firmware has finished.\n" } else { "  The card's own start-up firmware has NOT finished (or the register cannot be read yet).\n" };
    out
}

/// The NVIDIA card's ROM, read through its registers.
pub fn rom(d: &PciDevice) -> Result<nvidia::Rom, String> {
    Ok(nvidia::read_rom(&mut Registers::of(d)?))
}
