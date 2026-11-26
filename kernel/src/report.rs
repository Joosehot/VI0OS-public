//! The boot report: what the kernel found in the machine, written to the boot disk
//! as `\VO\REPORT.TXT` before the kernel takes the machine over, with the NVIDIA
//! card's ROM beside it as `\VO\VBIOS.ROM`. On a machine where VO has no keyboard
//! yet (USB), this is how its findings come back.
use crate::{disk::Disk, efi, gpu};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use vi0_arch::pci::PciDevice;
use vi0_arch::rtc::Time;

pub const DIRECTORY: &str = "VO";
pub const REPORT: &str = "VO\\REPORT.TXT";
pub const ROM: &str = "VO\\VBIOS.ROM";
/// NVIDIA's firmware files, under the short names VO gives them on the boot disk
/// (scripts/usb.ps1 copies them there), with the names NVIDIA ships them under.
pub const FIRMWARE: &[(&str, &str)] = &[
    ("VO\\FW\\BOOTER.BIN", "booter_load-535.113.01.bin"),
    ("VO\\FW\\UNLOAD.BIN", "booter_unload-535.113.01.bin"),
    ("VO\\FW\\BOOTLDR.BIN", "bootloader-535.113.01.bin"),
    ("VO\\FW\\GSP.BIN", "gsp-535.113.01.bin"),
];

/// A short fingerprint of a file's bytes (FNV-1a, 32 bits): enough to see on the host
/// that the kernel read the file whole.
pub fn fingerprint(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5u32, |h, b| (h ^ *b as u32).wrapping_mul(0x0100_0193))
}

pub struct Facts<'a> {
    pub cpu: &'a str,
    pub clock: Option<Time>,
    pub screen: Option<(usize, usize)>,
    pub serial: bool,
    pub devices: &'a [PciDevice],
}

/// The firmware's maker, as it names itself.
fn firmware(st: *mut efi::SystemTable) -> String {
    let mut name = String::new();
    // SAFETY: the system table of this boot; the name ends in a zero and is cut at 64 characters anyway.
    unsafe {
        let text = (*st).firmware_vendor;
        for i in 0..64 {
            if text.is_null() || *text.add(i) == 0 {
                break;
            }
            name.push(char::from_u32(*text.add(i) as u32).filter(|c| !c.is_control()).unwrap_or('?'));
        }
        format!("{name}, revision {:#x}", (*st).firmware_revision)
    }
}

pub struct Report {
    pub text: String,
    /// One line for the screen: where the report went, or why it went nowhere.
    pub notice: String,
    /// The firmware files found on the boot disk: NVIDIA's name for each, and its bytes.
    pub firmware: Vec<(&'static str, &'static [u8])>,
}

/// Builds the report and writes it to the boot disk.
///
/// # Safety
/// Boot services must still run, and `image` must be the handle given to `efi_main`.
pub unsafe fn write(st: *mut efi::SystemTable, image: efi::Handle, facts: &Facts) -> Report {
    let mut text = String::from("VO boot report\nwritten by the kernel before it took the machine over\n\n");
    if let Some(now) = facts.clock {
        text += &format!("clock     {now}\n");
    }
    text += &format!("CPU       {}\n", facts.cpu);
    text += &format!("firmware  {}\n", firmware(st));
    match facts.screen {
        Some((w, h)) => text += &format!("screen    {w} x {h}\n"),
        None => text += "screen    none\n",
    }
    text += if facts.serial { "serial    COM1 is there\n" } else { "serial    no COM1 port\n" };

    text += &format!("\nPCI devices ({})\n", facts.devices.len());
    for d in facts.devices {
        text += &format!("  {:02x}:{:02x}.{}  {:04x}:{:04x}  {}\n", d.bus, d.device, d.function, d.vendor, d.device_id, gpu::device_name(d));
    }
    text += "\nGraphics devices\n";
    text += &gpu::describe(facts.devices);

    let bs = &*(*st).boot_services;
    let disk = Disk::open(bs, image);
    let mut rom = None;
    if let Some(card) = gpu::nvidia_card(facts.devices) {
        text += "\nThe NVIDIA card's state (register offset, value, name)\n";
        text += &gpu::state(card);
        text += "\nThe NVIDIA card's ROM\n";
        match gpu::rom(card) {
            Ok(read) => {
                text += &format!("  {} bytes read from its registers at {:#x}.\n", read.bytes.len(), vi0_arch::nvidia::PROM);
                if read.was_hidden {
                    text += "  The ROM was hidden; VO showed it for the read and hid it again.\n";
                }
                text += &match read.image {
                    Some(at) => format!("  The first ROM image starts at {at:#x}.\n"),
                    None => String::from("  Nothing in those bytes looks like a ROM image.\n"),
                };
                for line in vi0_arch::vbios::describe(&read.bytes) {
                    text += &format!("  {line}\n");
                }
                text += "\nFWSEC, the first program to run on the card\n";
                let go = disk.as_ref().is_ok_and(|disk| disk.exists(crate::fwsec::GO));
                text += &crate::fwsec::section(bs, card, &read.bytes, go);
                rom = Some(read.bytes);
            }
            Err(why) => text += &format!("  {why}\n"),
        }
    }

    let mut firmware = Vec::new();
    text += "\nNVIDIA's firmware files on the boot disk\n";
    for (path, name) in FIRMWARE {
        let read = match &disk {
            Ok(disk) => disk.read(path),
            Err(status) => Err(*status),
        };
        text += &match read {
            Ok(Some(bytes)) => {
                firmware.push((*name, bytes));
                let mut lines = format!("  \\{path}  {} bytes, fingerprint {:08x}  ({name})\n", bytes.len(), fingerprint(bytes));
                for line in vi0_arch::gspfw::describe(name, bytes) {
                    lines += &format!("      {line}\n");
                }
                lines
            }
            Ok(None) => format!("  \\{path}  not there  ({name})\n"),
            Err(status) => format!("  \\{path}  could not be read (the firmware said {status:#x})\n"),
        };
    }

    let saved = disk.and_then(|disk| {
        disk.directory(DIRECTORY)?;
        if let Some(bytes) = &rom {
            // The ROM first, so that the report can say whether it was saved.
            match disk.write(ROM, bytes) {
                Ok(()) => text += &format!("  Saved on the boot disk as \\{ROM}.\n"),
                Err(status) => text += &format!("  It could not be saved on the boot disk (the firmware said {status:#x}).\n"),
            }
        }
        disk.write(REPORT, text.replace('\n', "\r\n").as_bytes())
    });
    let notice = match saved {
        Ok(()) => format!("The boot report is on the boot disk: \\{REPORT}. report shows it here."),
        Err(status) => format!("The boot report could not be written to the boot disk (the firmware said {status:#x}). report shows it here."),
    };
    Report { text, notice, firmware }
}
