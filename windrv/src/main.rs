//! vogpu.sys: VO's own Windows kernel driver. Windows lets only kernel code touch a
//! device's registers, so the hosted build of VO needs this to drive the NVIDIA
//! card with its own driver code (`vi0_arch`) instead of NVIDIA's.
//!
//! It is deliberately small and knows nothing of the card's workings. At load it
//! finds the NVIDIA display card on the PCI bus, maps its registers (BAR0) and
//! takes one piece of memory the card can read from. Then it serves requests from
//! `\\.\VoGpu` (administrators only): read or write a register, read or write the
//! card's PCI configuration, read or write that memory. Everything the card is
//! told to do is decided in VO, in user mode.
//!
//! Windows loads it only in test-signing mode (it is signed with our own
//! certificate, not Microsoft's): see docs/WINDRV.md.
#![no_std]
#![no_main]
#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_void;
use core::ptr::{addr_of, addr_of_mut, null_mut};

type Status = i32;
const SUCCESS: Status = 0;
const UNSUCCESSFUL: Status = 0xC000_0001u32 as i32;
const INVALID_PARAMETER: Status = 0xC000_000Du32 as i32;
const BUFFER_TOO_SMALL: Status = 0xC000_0023u32 as i32;
const NO_SUCH_DEVICE: Status = 0xC000_000Eu32 as i32;
const INSUFFICIENT_RESOURCES: Status = 0xC000_009Au32 as i32;

/// A counted UTF-16 string, as the kernel passes names.
#[repr(C)]
pub struct UnicodeString {
    length: u16,
    maximum_length: u16,
    buffer: *const u16,
}

// The kernel's structures, by the offsets of the fields used (x64).
const DRIVER_UNLOAD: usize = 0x68;
const DRIVER_MAJOR_FUNCTION: usize = 0x70;
const DRIVER_DEVICE_OBJECT: usize = 0x08;
const DEVICE_FLAGS: usize = 0x30;
const IRP_SYSTEM_BUFFER: usize = 0x18;
const IRP_STATUS: usize = 0x30;
const IRP_INFORMATION: usize = 0x38;
const IRP_STACK: usize = 0xB8;
const STACK_OUTPUT_LENGTH: usize = 0x08;
const STACK_INPUT_LENGTH: usize = 0x10;
const STACK_CONTROL_CODE: usize = 0x18;

const IRP_MJ_CREATE: usize = 0;
const IRP_MJ_CLOSE: usize = 2;
const IRP_MJ_DEVICE_CONTROL: usize = 14;
const DO_DEVICE_INITIALIZING: u32 = 0x80;
const FILE_DEVICE_UNKNOWN: u32 = 0x22;
const FILE_DEVICE_SECURE_OPEN: u32 = 0x100;
/// CTL_CODE(FILE_DEVICE_UNKNOWN, 0x800, METHOD_BUFFERED, FILE_READ_DATA | FILE_WRITE_DATA)
pub const IOCTL: u32 = FILE_DEVICE_UNKNOWN << 16 | 3 << 14 | 0x800 << 2;

const PAGE_READWRITE: u32 = 0x04;
const PAGE_NOCACHE: u32 = 0x200;
const PCI_CONFIGURATION: u32 = 4;

extern "system" {
    fn WdmlibIoCreateDeviceSecure(driver: *mut c_void, extension: u32, name: *const UnicodeString, kind: u32, characteristics: u32, exclusive: u8, sddl: *const UnicodeString, class: *const c_void, device: *mut *mut c_void) -> Status;
    fn IoCreateSymbolicLink(link: *const UnicodeString, device: *const UnicodeString) -> Status;
    fn IoDeleteSymbolicLink(link: *const UnicodeString) -> Status;
    fn IoDeleteDevice(device: *mut c_void);
    fn IofCompleteRequest(irp: *mut c_void, boost: i8);
    fn MmMapIoSpaceEx(physical: i64, bytes: usize, protect: u32) -> *mut c_void;
    fn MmUnmapIoSpace(address: *mut c_void, bytes: usize);
    fn MmAllocateContiguousNodeMemory(bytes: usize, lowest: i64, highest: i64, boundary: i64, protect: u32, node: u32) -> *mut c_void;
    fn MmFreeContiguousMemory(address: *mut c_void);
    fn MmGetPhysicalAddress(address: *mut c_void) -> i64;
    fn HalGetBusDataByOffset(kind: u32, bus: u32, slot: u32, buffer: *mut c_void, offset: u32, length: u32) -> u32;
    fn HalSetBusDataByOffset(kind: u32, bus: u32, slot: u32, buffer: *mut c_void, offset: u32, length: u32) -> u32;
}

/// NVIDIA cards' register window is this long.
const BAR0_LEN: usize = 16 << 20;
/// The memory the card reads from: one contiguous piece below 4 GiB.
/// 64 MiB is asked for first, then 4 MiB less each time until Windows has such a piece
/// in one run of pages, down to 4 MiB. NVIDIA's GSP firmware with its tables needs 39 MB:
/// halving from 64 skipped the 40 that a machine up for hours still had.
const DMA_MOST: usize = 64 << 20;
const DMA_STEP: usize = 4 << 20;

/// What the driver holds. One CPU or many, requests only read these after the load has set them.
struct Card {
    bus: u32,
    slot: u32,
    device_id: u32,
    bar0_physical: u64,
    bar0: *mut u8,
    dma: *mut u8,
    dma_len: usize,
    dma_physical: u64,
}
static mut CARD: Card = Card { bus: 0, slot: 0, device_id: 0, bar0_physical: 0, bar0: null_mut(), dma: null_mut(), dma_len: 0, dma_physical: 0 };
/// The PCI-to-PCI bridge whose secondary bus the card is on: (bus, slot), or (u32::MAX, 0) if none was found.
static mut BRIDGE: (u32, u32) = (u32::MAX, 0);

macro_rules! wide {
    ($name:ident, $text:literal) => {
        static $name: [u16; $text.len() + 1] = {
            let bytes = $text.as_bytes();
            let mut out = [0u16; $text.len() + 1];
            let mut i = 0;
            while i < bytes.len() {
                out[i] = bytes[i] as u16;
                i += 1;
            }
            out
        };
    };
}
wide!(DEVICE_NAME, "\\Device\\VoGpu");
wide!(LINK_NAME, "\\DosDevices\\VoGpu");
// The system and administrators, nobody else.
wide!(SDDL, "D:P(A;;GA;;;SY)(A;;GA;;;BA)");

fn string(text: &'static [u16]) -> UnicodeString {
    let bytes = ((text.len() - 1) * 2) as u16;
    UnicodeString { length: bytes, maximum_length: bytes + 2, buffer: text.as_ptr() }
}

unsafe fn config_read(bus: u32, slot: u32, offset: u32) -> Option<u32> {
    let mut value = 0u32;
    let got = HalGetBusDataByOffset(PCI_CONFIGURATION, bus, slot, addr_of_mut!(value).cast(), offset, 4);
    (got == 4).then_some(value)
}

/// The bridge above the card: class 06 04 (PCI-to-PCI bridge) whose secondary bus number is the card's bus.
unsafe fn find_bridge(card_bus: u32) -> Option<(u32, u32)> {
    for bus in 0..256u32 {
        for device in 0..32u32 {
            for function in 0..8u32 {
                let slot = device | function << 5;
                let Some(class) = config_read(bus, slot, 8) else { continue };
                if class >> 16 != 0x0604 {
                    continue;
                }
                if config_read(bus, slot, 0x18).is_some_and(|buses| (buses >> 8) & 0xFF == card_bus) {
                    return Some((bus, slot));
                }
            }
        }
    }
    None
}

/// The NVIDIA display card: its bus, slot (device in bits 0..5, function above), id and BAR0 address.
unsafe fn find_card() -> Option<(u32, u32, u32, u64)> {
    for bus in 0..256u32 {
        for device in 0..32u32 {
            for function in 0..8u32 {
                let slot = device | function << 5;
                let Some(id) = config_read(bus, slot, 0) else { continue };
                // Vendor 10DE, class 03 (display).
                if id & 0xFFFF != 0x10DE || config_read(bus, slot, 8).map_or(true, |c| c >> 24 != 0x03) {
                    continue;
                }
                let low = config_read(bus, slot, 0x10)?;
                // BAR0 must be memory; a 64-bit one has its upper half in the next register.
                if low & 1 != 0 {
                    continue;
                }
                let high = if low & 6 == 4 { config_read(bus, slot, 0x14)? } else { 0 };
                let address = (high as u64) << 32 | (low & !0xF) as u64;
                if address != 0 {
                    return Some((bus, slot, id >> 16, address));
                }
            }
        }
    }
    None
}

unsafe fn release() {
    let card = &mut *addr_of_mut!(CARD);
    if !card.bar0.is_null() {
        MmUnmapIoSpace(card.bar0.cast(), BAR0_LEN);
        card.bar0 = null_mut();
    }
    if !card.dma.is_null() {
        MmFreeContiguousMemory(card.dma.cast());
        card.dma = null_mut();
    }
}

#[no_mangle]
pub unsafe extern "system" fn DriverEntry(driver: *mut u8, _registry: *const UnicodeString) -> Status {
    let Some((bus, slot, device_id, bar0_physical)) = find_card() else { return NO_SUCH_DEVICE };
    let card = &mut *addr_of_mut!(CARD);
    *card = Card { bus, slot, device_id, bar0_physical, bar0: null_mut(), dma: null_mut(), dma_len: 0, dma_physical: 0 };
    *addr_of_mut!(BRIDGE) = find_bridge(bus).unwrap_or((u32::MAX, 0));
    card.bar0 = MmMapIoSpaceEx(bar0_physical as i64, BAR0_LEN, PAGE_READWRITE | PAGE_NOCACHE).cast();
    // Any node will do (MM_ANY_NODE_OK).
    card.dma_len = DMA_MOST;
    while card.dma.is_null() && card.dma_len >= DMA_STEP {
        card.dma = MmAllocateContiguousNodeMemory(card.dma_len, 0, 0xFFFF_FFFF, 0, PAGE_READWRITE, 0x8000_0000).cast();
        if card.dma.is_null() {
            card.dma_len -= DMA_STEP;
        }
    }
    if card.bar0.is_null() || card.dma.is_null() {
        release();
        return INSUFFICIENT_RESOURCES;
    }
    core::ptr::write_bytes(card.dma, 0, card.dma_len);
    card.dma_physical = MmGetPhysicalAddress(card.dma.cast()) as u64;

    let (name, link, sddl) = (string(&DEVICE_NAME), string(&LINK_NAME), string(&SDDL));
    let mut device: *mut c_void = null_mut();
    let status = WdmlibIoCreateDeviceSecure(driver.cast(), 0, &name, FILE_DEVICE_UNKNOWN, FILE_DEVICE_SECURE_OPEN, 0, &sddl, core::ptr::null(), &mut device);
    if status != SUCCESS {
        release();
        return status;
    }
    let status = IoCreateSymbolicLink(&link, &name);
    if status != SUCCESS {
        IoDeleteDevice(device);
        release();
        return status;
    }
    let functions = driver.add(DRIVER_MAJOR_FUNCTION) as *mut usize;
    *functions.add(IRP_MJ_CREATE) = open_close as *const () as usize;
    *functions.add(IRP_MJ_CLOSE) = open_close as *const () as usize;
    *functions.add(IRP_MJ_DEVICE_CONTROL) = control as *const () as usize;
    *(driver.add(DRIVER_UNLOAD) as *mut usize) = unload as *const () as usize;
    // METHOD_BUFFERED requests: the kernel copies both ways through one system buffer.
    let flags = (device as *mut u8).add(DEVICE_FLAGS) as *mut u32;
    *flags &= !DO_DEVICE_INITIALIZING;
    SUCCESS
}

/// Stops the card from reading and writing the machine's memory: clears the bus master bit of its
/// PCI command register (the status half is written as zero). True if the bit then reads clear.
unsafe fn silence_card() -> bool {
    let card = &*addr_of!(CARD);
    let Some(command) = config_read(card.bus, card.slot, 4) else { return false };
    let mut value = command & 0xFFFF & !4;
    if HalSetBusDataByOffset(PCI_CONFIGURATION, card.bus, card.slot, addr_of_mut!(value).cast(), 4, 4) != 4 {
        return false;
    }
    config_read(card.bus, card.slot, 4).is_some_and(|now| now & 4 == 0)
}

/// On 2026-11-27 unloading this driver crashed the owner's machine. The driver's memory for the
/// card (64 MiB) held the firmware that was running on the card and the queues it talks through;
/// the unload freed that memory while the card was still reading and writing it, so the card
/// wrote into memory Windows had given to something else. So: the card is silenced first (bus
/// mastering off), and if that cannot be confirmed the memory is NOT freed: it is left allocated
/// until the machine restarts, which costs 64 MiB and harms nothing.
unsafe extern "system" fn unload(driver: *mut u8) {
    let silent = silence_card();
    let link = string(&LINK_NAME);
    IoDeleteSymbolicLink(&link);
    let device = *(driver.add(DRIVER_DEVICE_OBJECT) as *const *mut c_void);
    if !device.is_null() {
        IoDeleteDevice(device);
    }
    if silent {
        release();
    } else {
        // Leave the card's memory alone; only the register mapping goes.
        let card = &mut *addr_of_mut!(CARD);
        if !card.bar0.is_null() {
            MmUnmapIoSpace(card.bar0.cast(), BAR0_LEN);
            card.bar0 = null_mut();
        }
    }
}

unsafe fn complete(irp: *mut u8, status: Status, written: usize) -> Status {
    *(irp.add(IRP_STATUS) as *mut Status) = status;
    *(irp.add(IRP_INFORMATION) as *mut usize) = written;
    IofCompleteRequest(irp.cast(), 0);
    status
}

unsafe extern "system" fn open_close(_device: *mut u8, irp: *mut u8) -> Status {
    complete(irp, SUCCESS, 0)
}

/// A request: what to do, where, and a value; bytes to write follow it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    op: u32,
    at: u32,
    value: u64,
}
const REQUEST_LEN: usize = core::mem::size_of::<Request>();

const OP_INFO: u32 = 0;
const OP_READ32: u32 = 1;
const OP_WRITE32: u32 = 2;
const OP_READ_BLOCK: u32 = 3;
const OP_CONFIG_READ32: u32 = 4;
const OP_CONFIG_WRITE32: u32 = 5;
const OP_DMA_WRITE: u32 = 6;
const OP_DMA_READ: u32 = 7;
/// The bridge above the card: read any word of its configuration space; write only the word at
/// 0x3C, which holds the bridge control register (its secondary bus reset bit is what a reset of
/// the card without restarting the machine needs).
const OP_BRIDGE_CONFIG_READ32: u32 = 8;
const OP_BRIDGE_CONFIG_WRITE32: u32 = 9;
/// The card's other function (function 1, its HD audio): its configuration space, so that what
/// a bus reset clears there can be put back.
const OP_SIBLING_CONFIG_READ32: u32 = 10;
const OP_SIBLING_CONFIG_WRITE32: u32 = 11;

/// What `OP_INFO` answers.
#[repr(C)]
struct Info {
    version: u32,
    bus: u32,
    slot: u32,
    device_id: u32,
    bar0_physical: u64,
    bar0_len: u64,
    dma_physical: u64,
    dma_len: u64,
}

/// True when `len` bytes from `at` lie inside `whole`.
fn inside(at: usize, len: usize, whole: usize) -> bool {
    at.checked_add(len).is_some_and(|end| end <= whole)
}

unsafe extern "system" fn control(_device: *mut u8, irp: *mut u8) -> Status {
    let stack = *(irp.add(IRP_STACK) as *const *const u8);
    let code = *(stack.add(STACK_CONTROL_CODE) as *const u32);
    let input = *(stack.add(STACK_INPUT_LENGTH) as *const u32) as usize;
    let output = *(stack.add(STACK_OUTPUT_LENGTH) as *const u32) as usize;
    let buffer = *(irp.add(IRP_SYSTEM_BUFFER) as *const *mut u8);
    if code != IOCTL || buffer.is_null() || input < REQUEST_LEN {
        return complete(irp, INVALID_PARAMETER, 0);
    }
    // The system buffer holds the request and is overwritten by the answer: take the request out first.
    let request = (buffer as *const Request).read_unaligned();
    let card = &*addr_of!(CARD);
    let at = request.at as usize;
    let register = |offset: usize| card.bar0.add(offset) as *mut u32;
    let (status, written) = match request.op {
        OP_INFO if output >= core::mem::size_of::<Info>() => {
            (buffer as *mut Info).write_unaligned(Info { version: 1, bus: card.bus, slot: card.slot, device_id: card.device_id, bar0_physical: card.bar0_physical, bar0_len: BAR0_LEN as u64, dma_physical: card.dma_physical, dma_len: card.dma_len as u64 });
            (SUCCESS, core::mem::size_of::<Info>())
        }
        OP_READ32 if output >= 4 && at % 4 == 0 && inside(at, 4, BAR0_LEN) => {
            (buffer as *mut u32).write_unaligned(register(at).read_volatile());
            (SUCCESS, 4)
        }
        OP_WRITE32 if at % 4 == 0 && inside(at, 4, BAR0_LEN) => {
            register(at).write_volatile(request.value as u32);
            (SUCCESS, 0)
        }
        // Many registers in a row (the ROM), as many as the answer has room for.
        OP_READ_BLOCK if at % 4 == 0 && output >= 4 && inside(at, output & !3, BAR0_LEN) => {
            let words = output / 4;
            for i in 0..words {
                (buffer.add(4 * i) as *mut u32).write_unaligned(register(at + 4 * i).read_volatile());
            }
            (SUCCESS, words * 4)
        }
        OP_CONFIG_READ32 if output >= 4 && at % 4 == 0 && at < 0x1000 => match config_read(card.bus, card.slot, at as u32) {
            Some(value) => {
                (buffer as *mut u32).write_unaligned(value);
                (SUCCESS, 4)
            }
            None => (UNSUCCESSFUL, 0),
        },
        OP_CONFIG_WRITE32 if at % 4 == 0 && at < 0x1000 => {
            let mut value = request.value as u32;
            match HalSetBusDataByOffset(PCI_CONFIGURATION, card.bus, card.slot, addr_of_mut!(value).cast(), at as u32, 4) {
                4 => (SUCCESS, 0),
                _ => (UNSUCCESSFUL, 0),
            }
        }
        OP_BRIDGE_CONFIG_READ32 | OP_SIBLING_CONFIG_READ32 if output >= 4 && at % 4 == 0 && at < 0x1000 => {
            let bridge = *addr_of!(BRIDGE);
            let (bus, slot) = if request.op == OP_BRIDGE_CONFIG_READ32 { bridge } else { (card.bus, card.slot & 0x1F | 1 << 5) };
            match if bus == u32::MAX { None } else { config_read(bus, slot, at as u32) } {
                Some(value) => {
                    (buffer as *mut u32).write_unaligned(value);
                    (SUCCESS, 4)
                }
                None => (UNSUCCESSFUL, 0),
            }
        }
        OP_BRIDGE_CONFIG_WRITE32 | OP_SIBLING_CONFIG_WRITE32 if at % 4 == 0 && at < 0x1000 && (request.op == OP_SIBLING_CONFIG_WRITE32 || at == 0x3C) => {
            let bridge = *addr_of!(BRIDGE);
            let (bus, slot) = if request.op == OP_BRIDGE_CONFIG_WRITE32 { bridge } else { (card.bus, card.slot & 0x1F | 1 << 5) };
            let mut value = request.value as u32;
            match if bus == u32::MAX { 0 } else { HalSetBusDataByOffset(PCI_CONFIGURATION, bus, slot, addr_of_mut!(value).cast(), at as u32, 4) } {
                4 => (SUCCESS, 0),
                _ => (UNSUCCESSFUL, 0),
            }
        }
        OP_DMA_WRITE if inside(at, input - REQUEST_LEN, card.dma_len) => {
            core::ptr::copy_nonoverlapping(buffer.add(REQUEST_LEN), card.dma.add(at), input - REQUEST_LEN);
            (SUCCESS, 0)
        }
        OP_DMA_READ if output > 0 && inside(at, output, card.dma_len) => {
            core::ptr::copy_nonoverlapping(card.dma.add(at), buffer, output);
            (SUCCESS, output)
        }
        OP_INFO | OP_READ32 | OP_READ_BLOCK | OP_CONFIG_READ32 | OP_BRIDGE_CONFIG_READ32 | OP_SIBLING_CONFIG_READ32 | OP_DMA_READ if output < 4 => (BUFFER_TOO_SMALL, 0),
        _ => (INVALID_PARAMETER, 0),
    };
    complete(irp, status, written)
}

/// The linker asks for this when floating point appears anywhere in the libraries.
#[no_mangle]
pub static _fltused: i32 = 0;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // Nothing here panics by design (no indexing, no arithmetic that can overflow unchecked);
    // if it ever does, stopping this thread is all a driver without a debugger can do.
    loop {
        core::hint::spin_loop();
    }
}
