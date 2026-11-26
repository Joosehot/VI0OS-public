//! The VO shell on bare metal: the same prompt and line editor as the hosted shell
//! (vi0_core::line), fed by the PS/2 keyboard and the serial port, drawn on the
//! framebuffer and mirrored to the serial port. This build has no GPU driver yet,
//! so the commands that need a model say so instead of running one.
use crate::tty::Tty;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use crate::gpu::device_name;
use crate::report::Report;
use vi0_arch::pci::{self, PciDevice};
use vi0_arch::rtc::Time;
use vi0_core::line::{nearest, Decoder, Editor, Event};

pub const PROMPT: &str = "vo> ";

/// name, arguments, what it does
const COMMANDS: &[(&str, &str, &str)] = &[
    ("status", "", "uptime, memory, screen, interrupts"),
    ("devices", "", "what is on the PCI bus"),
    ("gpu", "", "the graphics devices and what VO can tell of them"),
    ("report", "", "the boot report, as it was written to the boot disk"),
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
    pub report: Report,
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
        tty.out(&format!("{}\n", m.report.notice));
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
            "gpu" => tty.out(&crate::gpu::describe(&self.machine.devices)),
            "report" => tty.out(&self.machine.report.text),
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
        let firmware: u64 = m.report.firmware.iter().map(|f| f.1.len() as u64).sum();
        tty.out(&format!(
            "firmware    {} of NVIDIA's {} files were on the boot disk ({} KiB in memory)\n",
            m.report.firmware.len(),
            crate::report::FIRMWARE.len(),
            firmware / 1024
        ));
    }
}
