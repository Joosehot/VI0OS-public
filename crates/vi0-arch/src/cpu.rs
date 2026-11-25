//! x86_64 descriptor tables: GDT entries, the TSS descriptor, IDT gates, exception info.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

pub const KERNEL_CODE: u16 = 0x08;
pub const KERNEL_DATA: u16 = 0x10;
pub const USER_DATA: u16 = 0x1B;
pub const USER_CODE: u16 = 0x23;
pub const TSS_SELECTOR: u16 = 0x28;

pub fn null_descriptor() -> u64 {
    0
}

pub fn kernel_code64() -> u64 {
    0x00AF_9A00_0000_FFFF
}

pub fn kernel_data() -> u64 {
    0x00CF_9200_0000_FFFF
}

pub fn user_code64() -> u64 {
    0x00AF_FA00_0000_FFFF
}

pub fn user_data() -> u64 {
    0x00CF_F200_0000_FFFF
}

/// A 64-bit available TSS descriptor (type 0x9, present, DPL 0), 16 bytes.
pub fn tss_descriptor(base: u64, limit: u32) -> [u64; 2] {
    let limit = limit as u64;
    let low = (limit & 0xFFFF)
        | (base & 0xFF_FFFF) << 16
        | 0x89u64 << 40
        | ((limit >> 16) & 0xF) << 48
        | ((base >> 24) & 0xFF) << 56;
    [low, base >> 32]
}

pub fn gdt(tss_base: u64) -> [u64; 7] {
    let t = tss_descriptor(tss_base, 103);
    [
        null_descriptor(),
        kernel_code64(),
        kernel_data(),
        user_data(),
        user_code64(),
        t[0],
        t[1],
    ]
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdtEntry {
    pub offset_low: u16,
    pub selector: u16,
    pub ist: u8,
    pub type_attr: u8,
    pub offset_mid: u16,
    pub offset_high: u32,
    pub reserved: u32,
}

impl IdtEntry {
    pub fn new(handler: u64, selector: u16, ist: u8, dpl: u8, trap: bool) -> IdtEntry {
        IdtEntry {
            offset_low: handler as u16,
            selector,
            ist: ist & 7,
            type_attr: 0x80 | (dpl & 3) << 5 | if trap { 0xF } else { 0xE },
            offset_mid: (handler >> 16) as u16,
            offset_high: (handler >> 32) as u32,
            reserved: 0,
        }
    }

    pub fn missing() -> IdtEntry {
        IdtEntry::default()
    }

    pub fn handler(&self) -> u64 {
        self.offset_low as u64 | (self.offset_mid as u64) << 16 | (self.offset_high as u64) << 32
    }

    pub fn present(&self) -> bool {
        self.type_attr & 0x80 != 0
    }
}

pub const EXCEPTION_NAMES: [&str; 32] = [
    "Divide Error", "Debug", "NMI", "Breakpoint", "Overflow", "Bound Range Exceeded",
    "Invalid Opcode", "Device Not Available", "Double Fault", "Coprocessor Segment Overrun",
    "Invalid TSS", "Segment Not Present", "Stack-Segment Fault", "General Protection Fault",
    "Page Fault", "Reserved", "x87 Floating-Point Exception", "Alignment Check", "Machine Check",
    "SIMD Floating-Point Exception", "Virtualization Exception", "Control Protection Exception",
    "Reserved", "Reserved", "Reserved", "Reserved", "Reserved", "Reserved",
    "Hypervisor Injection Exception", "VMM Communication Exception", "Security Exception",
    "Reserved",
];

pub fn has_error_code(vector: u8) -> bool {
    matches!(vector, 8 | 10 | 11 | 12 | 13 | 14 | 17 | 21 | 29 | 30)
}

pub fn page_fault_reason(error_code: u64) -> String {
    let access = if error_code & 2 != 0 { "write to" } else { "read from" };
    let page = if error_code & 1 != 0 { "a protected page" } else { "a non-present page" };
    let mode = if error_code & 4 != 0 { "user" } else { "kernel" };
    let fetch = if error_code & 0x10 != 0 { ", instruction fetch" } else { "" };
    format!("{} {} in {} mode{}", access, page, mode, fetch)
}
