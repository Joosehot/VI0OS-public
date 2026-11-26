//! The VI0OS bare-metal kernel: boots from UEFI, takes the memory map and the
//! framebuffer, leaves boot services, takes the interrupts over (timer, keyboard)
//! and starts the VO shell on the screen and the serial port.
#![no_std]
#![no_main]

extern crate alloc;

mod disk;
mod efi;
mod fwsec;
mod gpu;
mod heap;
mod hw;
mod interrupts;
mod report;
mod shell;
mod tty;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use vi0_arch::fbcon::{self, Console};
use vi0_arch::frames::{self, FrameAllocator, Region};
use vi0_arch::kbd::Keyboard;
use vi0_arch::uart::{PortIo, Uart, COM1};

/// x86 port I/O.
pub struct Ports;

impl PortIo for Ports {
    fn outb(&mut self, port: u16, value: u8) {
        interrupts::outb(port, value);
    }
    fn inb(&mut self, port: u16) -> u8 {
        interrupts::inb(port)
    }
}

#[global_allocator]
static HEAP: heap::Heap = heap::Heap::new();

/// The console once the kernel owns the machine; before that, text goes to `EARLY`.
static mut TTY: Option<tty::Tty> = None;
static mut EARLY: Option<Uart<Ports>> = None;
static mut RUNTIME: *mut efi::RuntimeServices = core::ptr::null_mut();

struct Early;

impl Write for Early {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        // SAFETY: one CPU; set at the top of efi_main, before anything prints.
        if let Some(uart) = unsafe { (*core::ptr::addr_of_mut!(EARLY)).as_mut() } {
            uart.write_str(s);
        }
        Ok(())
    }
}

fn tty() -> Option<&'static mut tty::Tty> {
    // SAFETY: one CPU; the interrupt handlers do not print, except the one that stops the machine.
    unsafe { (*core::ptr::addr_of_mut!(TTY)).as_mut() }
}

/// Prints on the firmware console as UCS-2 (only while boot services run).
fn efi_print(st: *mut efi::SystemTable, s: &str) {
    let mut buf = [0u16; 256];
    let mut n = 0;
    for c in s.chars() {
        if c == '\n' {
            buf[n] = '\r' as u16;
            n += 1;
        }
        buf[n] = if (c as u32) < 0x10000 { c as u16 } else { '?' as u16 };
        n += 1;
        if n >= buf.len() - 3 {
            break;
        }
    }
    buf[n] = 0;
    unsafe {
        let out = (*st).con_out;
        ((*out).output_string)(out, buf.as_ptr());
    }
}

/// The processor's own name for itself.
fn cpu_name() -> String {
    use core::arch::x86_64::__cpuid;
    #[allow(unused_unsafe)]
    let leaf = |n: u32| unsafe { __cpuid(n) };
    if leaf(0x8000_0000).eax < 0x8000_0004 {
        return String::from("x86-64 processor");
    }
    let mut bytes = Vec::new();
    for n in 0x8000_0002..=0x8000_0004u32 {
        let r = leaf(n);
        for v in [r.eax, r.ebx, r.ecx, r.edx] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let text: String = bytes.iter().take_while(|b| **b != 0).map(|b| *b as char).filter(|c| c.is_ascii() && !c.is_ascii_control()).collect();
    let words: Vec<&str> = text.split_whitespace().collect();
    words.join(" ")
}

#[no_mangle]
extern "efiapi" fn efi_main(image: efi::Handle, st: *mut efi::SystemTable) -> efi::Status {
    let mut uart = Uart::new(Ports, COM1);
    uart.init(115_200);
    let serial = uart.present();
    unsafe { *core::ptr::addr_of_mut!(EARLY) = Some(uart) };

    efi_print(st, "VI0OS: starting the kernel\n");
    let bs = unsafe { &*(*st).boot_services };
    unsafe {
        *core::ptr::addr_of_mut!(RUNTIME) = (*st).runtime_services as *mut efi::RuntimeServices;
        let watchdog: efi::SetWatchdogTimer = bs.get(efi::SET_WATCHDOG_TIMER);
        watchdog(0, 0, 0, core::ptr::null());
    }

    // The framebuffer, before boot services go away.
    let mut gop: *mut core::ffi::c_void = core::ptr::null_mut();
    let fb = unsafe {
        let locate: efi::LocateProtocol = bs.get(efi::LOCATE_PROTOCOL);
        if locate(&efi::GOP_GUID, core::ptr::null_mut(), &mut gop) == efi::SUCCESS && !gop.is_null() {
            let mode = &*(*(gop as *mut efi::Gop)).mode;
            let info = &*mode.info;
            Some((mode.frame_buffer_base, info.horizontal_resolution as usize, info.vertical_resolution as usize, info.pixels_per_scan_line as usize, mode.frame_buffer_size))
        } else {
            None
        }
    };

    // What the machine holds, written to the boot disk while the firmware can still write there.
    let cpu = cpu_name();
    let devices = vi0_arch::pci::enumerate(&mut hw::Config);
    let facts = report::Facts { cpu: &cpu, clock: interrupts::clock(), screen: fb.map(|(_, w, h, _, _)| (w, h)), serial, devices: &devices };
    // SAFETY: boot services run, and `image` is ours.
    let report = unsafe { report::write(st, image, &facts) };

    // The memory map, then leave boot services (retry once: the map key can go stale).
    static mut MAP: [u8; 64 * 1024] = [0; 64 * 1024];
    let map_buf = unsafe { &mut *core::ptr::addr_of_mut!(MAP) };
    let (mut size, mut key, mut desc_size, mut desc_version) = (0usize, 0usize, 0usize, 0u32);
    let mut exited = false;
    for _ in 0..2 {
        size = map_buf.len();
        let got = unsafe {
            let get: efi::GetMemoryMap = bs.get(efi::GET_MEMORY_MAP);
            get(&mut size, map_buf.as_mut_ptr(), &mut key, &mut desc_size, &mut desc_version)
        };
        if got != efi::SUCCESS {
            let _ = writeln!(Early, "GetMemoryMap failed: {got:#x}");
            continue;
        }
        let exit: efi::ExitBootServices = unsafe { bs.get(efi::EXIT_BOOT_SERVICES) };
        if exit(image, key) == efi::SUCCESS {
            exited = true;
            break;
        }
    }
    if !exited {
        let _ = writeln!(Early, "ExitBootServices failed; halting");
        halt();
    }

    // From here on VI0OS owns the machine.
    let mut regions = Vec::new();
    for i in 0..size / desc_size.max(1) {
        let d = unsafe { &*(map_buf.as_ptr().add(i * desc_size) as *const efi::MemoryDescriptor) };
        regions.push(Region { start: d.physical_start, pages: d.number_of_pages, kind: frames::uefi_kind(d.kind) });
    }
    let mut bitmap = alloc::vec![0u64; frames::bitmap_words(&regions)];
    let free_mib = FrameAllocator::new(&regions, &mut bitmap).free_frames() * frames::PAGE / (1 << 20);
    let machine = shell::Machine {
        screen: fb.map(|(_, w, h, _, _)| (w, h)),
        memory_mib: frames::usable_bytes(&regions) / (1 << 20),
        free_mib,
        regions: regions.len(),
        cpu,
        started: interrupts::clock(),
        devices,
        report,
    };

    let screen = fb.map(|(base, w, h, stride, bytes)| {
        // SAFETY: the GOP framebuffer is ours after ExitBootServices; identity-mapped by the firmware.
        let pixels = unsafe { core::slice::from_raw_parts_mut(base as *mut u32, (bytes / 4).min(stride * h)) };
        let mut con = Console::new(pixels, w, h, stride);
        con.clear();
        con
    });
    let mut uart = Uart::new(Ports, COM1);
    uart.init(115_200);
    unsafe { *core::ptr::addr_of_mut!(TTY) = Some(tty::Tty::new(uart, screen)) };
    let Some(tty) = tty() else { halt() };
    tty.set_colors(0x00F0C040, 0x00101018);
    for line in fbcon::banner_lines() {
        tty.out(line);
        tty.out("\n");
    }
    tty.set_colors(0x00E0E0E0, 0x00101018);

    // SAFETY: boot services are gone.
    unsafe { interrupts::init() };
    let mut shell = shell::Shell::new(machine);
    shell.greet(tty);

    // The shell's loop: bytes from the keyboard and the serial port, then sleep until
    // the next interrupt (the timer wakes it a hundred times a second at the latest).
    let mut keyboard = Keyboard::default();
    let mut bytes = Vec::new();
    loop {
        while let Some(code) = interrupts::scancode() {
            keyboard.feed(code, &mut bytes);
        }
        while let Some(b) = tty.serial.read_byte() {
            bytes.push(b);
        }
        for b in bytes.drain(..) {
            if let Some(power) = shell.byte(b, tty) {
                power_off(power, tty);
            }
        }
        unsafe { core::arch::asm!("hlt", options(nomem, nostack)) };
    }
}

/// Turns the machine off or starts it again, through the firmware's runtime service.
fn power_off(power: shell::Power, tty: &mut tty::Tty) -> ! {
    let (kind, text) = match power {
        shell::Power::Shutdown => (efi::RESET_SHUTDOWN, "VO is shutting down.\n"),
        shell::Power::Reboot => (efi::RESET_COLD, "VO is starting again.\n"),
    };
    tty.out(text);
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
        let runtime = *core::ptr::addr_of!(RUNTIME);
        if !runtime.is_null() {
            let reset: efi::ResetSystem = core::mem::transmute_copy(&(*runtime).fns[efi::RESET_SYSTEM]);
            reset(kind, efi::SUCCESS, 0, core::ptr::null());
        }
    }
    tty.out("The firmware did not turn the machine off. It is safe to switch it off now.\n");
    halt()
}

/// Says the same on the screen and the serial port, or on the serial port alone early in the boot.
fn report(f: impl Fn(&mut dyn Write)) {
    match tty() {
        Some(t) => f(t),
        None => f(&mut Early),
    }
}

/// A CPU exception: say what happened and where, and stop. Called from the interrupt handler.
pub fn exception(f: &interrupts::Frame) -> ! {
    let name = vi0_arch::cpu::EXCEPTION_NAMES.get(f.vector as usize).copied().unwrap_or("Unknown interrupt");
    let touched: u64;
    unsafe { core::arch::asm!("mov {}, cr2", out(reg) touched, options(nomem, nostack)) };
    report(|w| {
        let _ = writeln!(w, "\nKERNEL STOPPED: {name} (vector {}, error code {:#x})", f.vector, f.error);
        let _ = writeln!(w, "  at {:#x}, stack {:#x}, flags {:#x}", f.rip, f.rsp, f.rflags);
        if f.vector == 14 {
            let _ = writeln!(w, "  the address it touched: {touched:#x}");
        }
        let _ = writeln!(w, "The machine is halted. Switch it off and on again.");
    });
    halt()
}

fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("cli; hlt", options(nomem, nostack)) };
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    report(|w| {
        let _ = writeln!(w, "\nKERNEL PANIC: {info}");
        let _ = writeln!(w, "The machine is halted. Switch it off and on again.");
    });
    halt()
}
