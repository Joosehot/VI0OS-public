//! vi0_arch: the bare-metal kernel's building blocks (x86_64): serial port, framebuffer
//! console and font, frame allocator, page tables, descriptor tables, task scheduler,
//! ACPI, PCI, the PS/2 keyboard and the real-time clock. Pure logic behind traits, so every piece is tested on the host.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod uart;
pub mod fbcon;
pub mod frames;
pub mod paging;
pub mod cpu;
pub mod sched;
pub mod acpi;
pub mod pci;
pub mod kbd;
pub mod rtc;
pub mod nvidia;
pub mod vbios;
pub mod gspfw;
pub mod falcon;
pub mod msgq;
pub mod rpc;
pub mod wprlayout;
pub mod sequencer;
pub mod bootmem;
pub mod booter;
pub mod gspcore;
pub mod sysinfo;
pub mod bootloop;
pub mod rmalloc;
pub mod rmctrl;
pub mod rmobjects;
pub mod staticinfo;
pub mod rmsession;
pub mod vram;
pub mod vaspace;
pub mod gmmu;
pub mod vmsession;
pub mod fifoinfo;
pub mod chanalloc;
pub mod chanmem;
pub mod chansubmit;
pub mod chansession;
pub mod pushbuf;
pub mod cecopy;
pub mod grinfo;
pub mod grpromote;
pub mod grobjects;
pub mod grsession;
pub mod qmd;
pub mod queueprobe;
pub mod dispatch;
pub mod sm70;
pub mod launch;
pub mod lightmm;
pub mod lossless;
pub mod sm70sched;
pub mod sm70ops;
pub mod kernels;
pub mod sm70fp;
pub mod fpkernels;
pub mod sm70sim;
pub mod sm70sync;
pub mod sm70timed;
pub mod fpbench;
pub mod fpfill;
pub mod fpmatmul;
pub mod sm70bits;
pub mod bags;
pub mod bf16mv;
pub mod ticketbase;
pub mod ticketmv;
pub mod ticketmv8;
pub mod tilemm;
pub mod ticketlut;
pub mod roads;
pub mod ticketmm;
pub mod fedloop;
pub mod fmaloop;
pub mod gpu;
