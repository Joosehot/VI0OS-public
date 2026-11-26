//! The VO shell on bare metal: the same prompt and line editor as the hosted shell
//! (vi0_core::line), fed by the PS/2 keyboard and the serial port, drawn on the
//! framebuffer and mirrored to the serial port. This build has no GPU driver yet,
//! so the commands that need a model say so instead of running one.
use crate::tty::Tty;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use vi0_arch::nvidia;
use vi0_arch::pci::{self, Bar, PciDevice};
use vi0_arch::rtc::Time;
use vi0_core::line::{nearest, Decoder, Editor, Event};

pub const PROMPT: &str = "vo> ";

/// name, arguments, what it does
const COMMANDS: &[(&str, &str, &str)] = &[
    ("status", "", "uptime, memory, screen, interrupts"),
    ("devices", "", "what is on the PCI bus"),
    ("gpu", "", "the graphics devices and what VO can tell of them"),
    ("models", "", "the models (none on this build yet)"),
    ("help", "", "this list"),
    ("clear", "", "an empty screen"),
    ("fault", "", "a test: a CPU fault must stop the machine with a message"),
    ("reboot", "", "start the machine again"),
    ("shutdown", "", "turn the machine off"),
];
/// The hosted shell's commands that need the GPU.
const NEEDS_GPU: &[&str] = &["load", "unload", "chat", "ask", "add"];

/// What the machine is asked to do after a command.
pub enum Power {
    Shutdown,
    Reboot,
}

/// What the boot found, for `status`.
pub struct Machine {
    pub screen: Option<(usize, usize)>,
    pub memory_mib: u64,
    pub free_mib: u64,
    pub regions: usize,
    pub cpu: String,
    /// What the real-time clock said when the kernel started.
    pub started: Option<Time>,
    pub devices: Vec<PciDevice>,
}

/// "16 MiB"
fn size(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 30 && b % (1 << 30) == 0 => format!("{} GiB", b >> 30),
        b if b >= 1 << 20 => format!("{} MiB", b >> 20),
        b if b >= 1 << 10 => format!("{} KiB", b >> 10),
        b => format!("{b} bytes"),
    }
}

/// What a device is called: the card's name where VO knows it, or its maker and kind.
fn device_name(d: &PciDevice) -> String {
    if let (nvidia::VENDOR, Some(card)) = (d.vendor, nvidia::card_name(d.device_id)) {
        return format!("NVIDIA {card}");
    }
    match pci::vendor_name(d.vendor) {
        "" => pci::class_name(d.class, d.subclass).into(),
        maker => format!("{maker} {}", pci::class_name(d.class, d.subclass)),
    }
}

pub struct Shell {
    dec: Decoder,
    ed: Editor,
    machine: Machine,
}

fn complete(before: &str) -> Vec<String> {
    // Only the command itself is completed: no command here takes a name.
    if before.contains(char::is_whitespace) {
        return Vec::new();
    }
    COMMANDS.iter().map(|c| c.0).chain(NEEDS_GPU.iter().copied()).filter(|c| c.starts_with(before)).map(String::from).collect()
}

impl Shell {
    pub fn new(machine: Machine) -> Shell {
        Shell { dec: Decoder::default(), ed: Editor::new(Vec::new()), machine }
    }

    /// The first lines under the banner, and the first prompt.
    pub fn greet(&mut self, tty: &mut Tty) {
        let m = &self.machine;
        tty.out(&format!("\n{}, {} MiB of memory. No GPU driver in this build yet.\n", m.cpu, m.memory_mib));
        if let Some(now) = m.started {
            tty.out(&format!("The machine's clock says {now}.\n"));
        }
        tty.out("Type help for the commands.\n\n");
        self.prompt(tty);
    }

    fn prompt(&mut self, tty: &mut Tty) {
        tty.start_line();
        tty.line(PROMPT, &self.ed.text(), self.ed.after(), true);
    }

    /// One byte from the keyboard or the serial port.
    pub fn byte(&mut self, b: u8, tty: &mut Tty) -> Option<Power> {
        let mut keys = Vec::new();
        self.dec.feed(b, &mut keys);
        for k in keys {
            match self.ed.key(k, &complete) {
                Event::None | Event::Eof => {}
                Event::Edit => tty.line(PROMPT, &self.ed.text(), self.ed.after(), true),
                Event::Line(line) => {
                    tty.line(PROMPT, &line, 0, false);
                    tty.out("\n");
                    let line = line.trim();
                    if !line.is_empty() {
                        if let Some(power) = self.command(line, tty) {
                            return Some(power);
                        }
                        self.ed.remember(line);
                    }
                    self.prompt(tty);
                }
                Event::Cancel => {
                    tty.line(PROMPT, "", 0, false);
                    tty.out("^C\n(shutdown turns the machine off)\n");
                    self.prompt(tty);
                }
                Event::Clear => {
                    tty.clear();
                    self.prompt(tty);
                }
                Event::List(found) => {
                    tty.line(PROMPT, &self.ed.text(), 0, false);
                    tty.out(&format!("\n{}\n", found.join("   ")));
                    self.prompt(tty);
                }
            }
        }
        None
    }

    fn command(&mut self, line: &str, tty: &mut Tty) -> Option<Power> {
        let cmd = line.split_whitespace().next().unwrap_or("");
        match cmd {
            "help" | "?" => {
                tty.out("Commands:\n");
                for (name, args, what) in COMMANDS {
                    tty.out(&format!("  {:<12} {what}\n", format!("{name} {args}")));
                }
                tty.out("\nTab completes a command. The up and down arrows bring back earlier lines.\n");
                tty.out("load, chat, ask and add need the GPU: they are in the hosted build (vo.cmd on Windows).\n");
            }
            "status" => self.status(tty),
            "devices" => {
                for d in &self.machine.devices {
                    tty.out(&format!("{:02x}:{:02x}.{}  {:04x}:{:04x}  {}\n", d.bus, d.device, d.function, d.vendor, d.device_id, device_name(d)));
                }
                tty.out(&format!("{} devices on the PCI bus.\n", self.machine.devices.len()));
            }
            "gpu" => self.gpu(tty),
            "models" | "ls" => tty.out("No models: this build cannot reach the GPU yet, so it has no model store.\n"),
            "clear" | "cls" => tty.clear(),
            "fault" => {
                tty.out("Running an instruction that does not exist. The kernel must say so and stop.
");
                // SAFETY: the point is the exception.
                unsafe { core::arch::asm!("ud2", options(nomem, nostack)) };
            }
            "reboot" => return Some(Power::Reboot),
            "shutdown" | "exit" | "quit" => return Some(Power::Shutdown),
            c if NEEDS_GPU.contains(&c) => {
                tty.out(&format!("! {c} needs the GPU, and this build has no GPU driver yet.\n"));
                tty.out("  Models run in the hosted build: vo.cmd on Windows.\n");
            }
            _ => {
                let all: Vec<&str> = COMMANDS.iter().map(|c| c.0).collect();
                match nearest(&all, cmd).as_slice() {
                    [] => tty.out(&format!("! There is no command \"{cmd}\". help lists the commands.\n")),
                    near => tty.out(&format!("! There is no command \"{cmd}\". Did you mean {}? help lists them all.\n", near.join(" or "))),
                }
            }
        }
        None
    }

    /// The graphics devices: where they are, their memory windows, and for the ones VO
    /// knows a register read from the device itself.
    fn gpu(&self, tty: &mut Tty) {
        let shown: Vec<&PciDevice> = self.machine.devices.iter().filter(|d| pci::is_display(d)).collect();
        if shown.is_empty() {
            return tty.out("No display or GPU device on the PCI bus.\n");
        }
        for d in shown {
            tty.out(&format!("{} ({:04x}:{:04x}) at {:02x}:{:02x}.{}\n", device_name(d), d.vendor, d.device_id, d.bus, d.device, d.function));
            for i in 0..6 {
                match pci::bar(d, i) {
                    Some(Bar::Memory { address, prefetchable, is64 }) => {
                        let bytes = pci::bar_size(&mut crate::hw::Config, d, i).map_or(String::from("size unknown"), size);
                        let kind = if prefetchable { ", prefetchable" } else { "" };
                        let purpose = match (d.vendor, nvidia::bar_purpose(i)) {
                            (nvidia::VENDOR, p) if !p.is_empty() => format!(": {p}"),
                            _ => String::new(),
                        };
                        tty.out(&format!("  BAR{i}  {bytes} at {address:#x}, {}-bit{kind}{purpose}\n", if is64 { 64 } else { 32 }));
                    }
                    Some(Bar::Io { port }) => tty.out(&format!("  BAR{i}  I/O ports from {port:#x}\n")),
                    None => {}
                }
            }
            let registers = |bar: usize| match pci::bar(d, bar) {
                Some(Bar::Memory { address, .. }) => Some(address),
                _ => None,
            };
            if d.vendor == nvidia::VENDOR {
                self.nvidia(tty, registers(0));
            } else if (d.vendor, d.device_id) == (0x1234, 0x1111) {
                // QEMU's standard VGA: BAR2 holds the Bochs display registers from 0x500, the id first.
                match registers(2).and_then(|at| crate::hw::read16(at + 0x500)) {
                    Some(id) => tty.out(&format!("  QEMU's emulated display card. Its display interface answers with id {id:#06x}.\n")),
                    None => tty.out("  QEMU's emulated display card. Its registers are not mapped, so they were not read.\n"),
                }
            }
        }
        tty.out("No GPU driver in this build yet: nothing here can run a model.\n");
    }

    fn nvidia(&self, tty: &mut Tty, bar0: Option<u64>) {
        let Some(at) = bar0 else { return tty.out("  The card shows no BAR0, where its registers should be.\n") };
        let Some(boot0) = crate::hw::read32(at + nvidia::BOOT_0) else {
            return tty.out(&format!("  Its registers at {at:#x} are not mapped by the page tables in use, so they were not read.\n"));
        };
        let Some(chip) = nvidia::chip(boot0) else {
            return tty.out(&format!("  Its first register reads {boot0:#010x}: the card does not answer.\n"));
        };
        let name = chip.name().map_or(format!("chipset {:#x}", chip.chipset), String::from);
        tty.out(&format!("  chip  {name} ({}), revision {:02X}; its first register reads {boot0:#010x}\n", chip.family(), chip.revision));
        if chip.needs_firmware() {
            tty.out("  This chip does nothing until NVIDIA's signed GSP firmware runs on it, and VO cannot load that yet (docs/GPU.md).\n");
        }
    }

    fn status(&self, tty: &mut Tty) {
        let m = &self.machine;
        let ticks = crate::interrupts::ticks();
        // Counted from the real-time clock: the timer interrupt can lose ticks, the clock does not.
        let now = crate::interrupts::clock();
        let seconds = match (now, m.started) {
            (Some(now), Some(started)) if now.seconds() >= started.seconds() => now.seconds() - started.seconds(),
            _ => ticks / crate::interrupts::TIMER_HZ,
        };
        let up = match (seconds / 3600, seconds / 60 % 60, seconds % 60) {
            (0, 0, s) => format!("{s} s"),
            (0, min, s) => format!("{min} min {s} s"),
            (h, min, _) => format!("{h} h {min} min"),
        };
        let (live, high) = crate::heap::used();
        tty.out(&format!("VI0OS on bare metal, up {up}\n\n"));
        if let Some(now) = now {
            tty.out(&format!("clock       {now} (the machine's own clock)\n"));
        }
        tty.out(&format!("CPU         {}\n", m.cpu));
        tty.out(&format!("memory      {} MiB free of {} MiB ({} regions in the firmware's map)\n", m.free_mib, m.memory_mib, m.regions));
        tty.out(&format!("kernel heap {} KiB in use, {} KiB touched, of {} KiB\n", live / 1024, high / 1024, crate::heap::SIZE / 1024));
        match m.screen {
            Some((w, h)) => tty.out(&format!("screen      {w} x {h}, {} x {} characters\n", w / 8, h / 16)),
            None => tty.out("screen      none: serial port only\n"),
        }
        tty.out(&format!(
            "interrupts  {ticks} timer ticks ({} a second), {} bytes from the keyboard, {} unexpected\n",
            crate::interrupts::TIMER_HZ,
            crate::interrupts::keys(),
            crate::interrupts::unexpected()
        ));
        let gpus: Vec<String> = m.devices.iter().filter(|d| pci::is_display(d)).map(device_name).collect();
        match gpus.is_empty() {
            true => tty.out("GPU         none on the PCI bus\n"),
            false => tty.out(&format!("GPU         {}; no driver yet (gpu tells more)\n", gpus.join(", "))),
        }
    }
}
