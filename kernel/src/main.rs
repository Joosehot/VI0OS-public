//! The VI0OS bare-metal kernel, milestone 0: boots from UEFI, prints the banner
//! on the firmware console and the serial port, takes the memory map, leaves
//! boot services and draws the banner on the framebuffer with its own font.
#![no_std]
#![no_main]

extern crate alloc;

mod efi;

use core::fmt::Write;
use vi0_arch::fbcon::{self, Console};
use vi0_arch::frames::{self, FrameAllocator, Region};
use vi0_arch::uart::{PortIo, Uart, COM1};

/// x86 port I/O.
struct Ports;

impl PortIo for Ports {
    fn outb(&mut self, port: u16, value: u8) {
        unsafe { core::arch::asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack)) };
    }
    fn inb(&mut self, port: u16) -> u8 {
        let v: u8;
        unsafe { core::arch::asm!("in al, dx", out("al") v, in("dx") port, options(nomem, nostack)) };
        v
    }
}

struct Serial(Uart<Ports>);

impl Write for Serial {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0.write_str(s);
        Ok(())
    }
}

/// A bump allocator over a static arena: the kernel's heap until paging owns memory.
mod heap {
    use core::alloc::{GlobalAlloc, Layout};
    use core::sync::atomic::{AtomicUsize, Ordering};

    const SIZE: usize = 8 << 20;
    #[repr(align(4096))]
    #[allow(dead_code)]
    struct Arena([u8; SIZE]);
    static mut ARENA: Arena = Arena([0; SIZE]);
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    pub struct Bump;

    unsafe impl GlobalAlloc for Bump {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let base = core::ptr::addr_of_mut!(ARENA) as usize;
            let mut cur = NEXT.load(Ordering::Relaxed);
            loop {
                let start = (base + cur).next_multiple_of(l.align()) - base;
                let end = start + l.size();
                if end > SIZE {
                    return core::ptr::null_mut();
                }
                match NEXT.compare_exchange(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return (base + start) as *mut u8,
                    Err(c) => cur = c,
                }
            }
        }
        unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
    }

    pub fn used() -> usize {
        NEXT.load(Ordering::Relaxed)
    }
}

#[global_allocator]
static HEAP: heap::Bump = heap::Bump;

static mut SERIAL: Option<Serial> = None;

fn serial() -> &'static mut Serial {
    // SAFETY: one CPU, no interrupts yet; set at the top of efi_main.
    unsafe { (*core::ptr::addr_of_mut!(SERIAL)).as_mut().unwrap_unchecked() }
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

#[no_mangle]
extern "efiapi" fn efi_main(image: efi::Handle, st: *mut efi::SystemTable) -> efi::Status {
    let mut uart = Uart::new(Ports, COM1);
    uart.init(115_200);
    unsafe { *core::ptr::addr_of_mut!(SERIAL) = Some(Serial(uart)) };

    // Serial only: firmware often mirrors its console to the same port.
    for line in fbcon::banner_lines() {
        let _ = writeln!(serial(), "{line}");
    }
    efi_print(st, "VI0OS: starting the kernel\n");
    let bs = unsafe { &*(*st).boot_services };
    unsafe {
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
    match fb {
        Some((base, w, h, stride, _)) => {
            let _ = writeln!(serial(), "framebuffer: {w}x{h} (stride {stride}) at {base:#x}");
        }
        None => {
            let _ = writeln!(serial(), "framebuffer: none");
        }
    }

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
            let _ = writeln!(serial(), "GetMemoryMap failed: {got:#x}");
            continue;
        }
        let exit: efi::ExitBootServices = unsafe { bs.get(efi::EXIT_BOOT_SERVICES) };
        if exit(image, key) == efi::SUCCESS {
            exited = true;
            break;
        }
    }
    if !exited {
        let _ = writeln!(serial(), "ExitBootServices failed; halting");
        halt();
    }

    // From here on VI0OS owns the machine.
    let mut regions = alloc::vec::Vec::new();
    for i in 0..size / desc_size.max(1) {
        let d = unsafe { &*(map_buf.as_ptr().add(i * desc_size) as *const efi::MemoryDescriptor) };
        regions.push(Region { start: d.physical_start, pages: d.number_of_pages, kind: frames::uefi_kind(d.kind) });
    }
    let words = frames::bitmap_words(&regions);
    let mut bitmap = alloc::vec![0u64; words];
    let alloc = FrameAllocator::new(&regions, &mut bitmap);
    let free_mib = alloc.free_frames() * frames::PAGE / (1 << 20);
    let _ = writeln!(serial(), "memory: {} regions, {free_mib} MiB free, heap {} KiB", regions.len(), heap::used() / 1024);

    if let Some((base, w, h, stride, bytes)) = fb {
        // SAFETY: the GOP framebuffer is ours after ExitBootServices; identity-mapped by the firmware.
        let pixels = unsafe { core::slice::from_raw_parts_mut(base as *mut u32, (bytes / 4).min(stride * h)) };
        let mut con = Console::new(pixels, w, h, stride);
        con.clear();
        con.set_colors(0x00F0C040, 0x00101018);
        for line in fbcon::banner_lines() {
            con.write_str(line);
            con.write_str("\n");
        }
        con.set_colors(0x00E0E0E0, 0x00101018);
        let mut line = alloc::string::String::new();
        let _ = write!(line, "\nboot ok: {w}x{h} framebuffer, {} memory regions, {free_mib} MiB free\n", regions.len());
        con.write_str(&line);
        con.write_str("kernel core: next are interrupts, paging and the task scheduler.\n");
    }
    let _ = writeln!(serial(), "VI0OS kernel: boot complete, halting");
    halt()
}

fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("cli; hlt", options(nomem, nostack)) };
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    // SAFETY: may run before SERIAL is set; then nothing is printed.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(SERIAL)).as_mut() } {
        let _ = writeln!(s, "KERNEL PANIC: {info}");
    }
    halt()
}
