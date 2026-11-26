//! The machine's devices: PCI configuration space through the two ports every PC
//! has, and careful reads of device registers. A register is read only when the
//! page tables in use map it, so asking about a device can never fault the kernel.
use crate::interrupts::{inl, outl};
use vi0_arch::paging::{self, Mapper, PhysMem};
use vi0_arch::pci::{config_address, ConfigSpace, ConfigSpaceMut};

/// PCI configuration mechanism 1: the address to port 0xCF8, the data at 0xCFC.
pub struct Config;

impl ConfigSpace for Config {
    fn read32(&mut self, bus: u8, device: u8, function: u8, offset: u8) -> u32 {
        outl(0xCF8, config_address(bus, device, function, offset));
        inl(0xCFC)
    }
}

impl ConfigSpaceMut for Config {
    fn write32(&mut self, bus: u8, device: u8, function: u8, offset: u8, value: u32) {
        outl(0xCF8, config_address(bus, device, function, offset));
        outl(0xCFC, value);
    }
}

/// Physical memory as the firmware left it mapped: every address is itself.
struct Identity;

impl PhysMem for Identity {
    fn read(&self, table: u64, index: usize) -> u64 {
        // SAFETY: a page table the CPU is walking right now.
        unsafe { ((table + 8 * index as u64) as *const u64).read_volatile() }
    }
    fn write(&mut self, _: u64, _: usize, _: u64) {}
    fn alloc_table(&mut self) -> Option<u64> {
        None
    }
}

/// True when every page of `len` bytes from `address` is mapped at its own address.
pub fn mapped(address: u64, len: u64) -> bool {
    let (cr3, cr4): (u64, u64);
    unsafe {
        core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        core::arch::asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
    }
    // Five-level tables are not walked yet: then nothing counts as mapped.
    if cr4 & (1 << 12) != 0 {
        return false;
    }
    let mut memory = Identity;
    let tables = Mapper::new(cr3 & paging::ADDR_MASK, &mut memory);
    let mut page = address & !0xFFF;
    while page < address + len {
        if tables.translate(page) != Some(page) {
            return false;
        }
        page += 0x1000;
    }
    true
}

/// A device register; None when its address is not mapped.
pub fn read32(address: u64) -> Option<u32> {
    // SAFETY: mapped, and reading a register of a device we were told is there.
    mapped(address, 4).then(|| unsafe { (address as *const u32).read_volatile() })
}

pub fn read16(address: u64) -> Option<u16> {
    // SAFETY: as for `read32`.
    mapped(address, 2).then(|| unsafe { (address as *const u16).read_volatile() })
}
