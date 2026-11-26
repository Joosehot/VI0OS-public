//! FWSEC on the real card: the first program VO runs on the NVIDIA card's GSP
//! processor (`vi0_arch::falcon`), which makes the protected region at the top of
//! VRAM that the GSP firmware later lives in. It is the first thing that changes
//! the card, so it runs only when the owner asked for it: when `\VO\FWSEC.GO` is on
//! the boot disk. Without it only the plan is written: what a run would do, from
//! reads alone.
//!
//! It runs while the firmware's boot services are still there: the memory the card
//! reads the program from comes from them, and so does the time to measure the
//! processor's clock against.
use crate::{efi, gpu, hw};
use alloc::format;
use alloc::string::String;
use vi0_arch::falcon::{self, Clock, Dma};
use vi0_arch::pci::{ConfigSpace, ConfigSpaceMut, PciDevice};

/// The file whose presence on the boot disk lets FWSEC run.
pub const GO: &str = "VO\\FWSEC.GO";

/// Time from the processor's cycle counter, measured once against the firmware's own wait.
pub struct Tsc {
    start: u64,
    per_micro: u64,
}

fn cycles() -> u64 {
    // SAFETY: every x86-64 processor has the counter.
    unsafe { core::arch::x86_64::_rdtsc() }
}

impl Tsc {
    /// # Safety
    /// Boot services must still run.
    pub unsafe fn measured(bs: &efi::BootServices) -> Tsc {
        let stall: efi::Stall = bs.get(efi::STALL);
        let before = cycles();
        stall(20_000);
        Tsc { start: cycles(), per_micro: ((cycles() - before) / 20_000).max(1) }
    }
}

impl Clock for Tsc {
    fn micros(&mut self) -> u64 {
        (cycles() - self.start) / self.per_micro
    }
}

/// Memory the card reads from: whole pages below 4 GiB, at their own address.
pub struct Pages {
    at: u64,
    len: usize,
}

impl Pages {
    /// # Safety
    /// Boot services must still run.
    pub unsafe fn below_4g(bs: &efi::BootServices, bytes: usize) -> Result<Pages, efi::Status> {
        let allocate: efi::AllocatePages = bs.get(efi::ALLOCATE_PAGES);
        let pages = bytes.div_ceil(4096);
        // Kind 1: anywhere at or below the address given.
        let mut at = 0xFFFF_FFFFu64;
        let status = allocate(1, efi::LOADER_DATA, pages, &mut at);
        if status != efi::SUCCESS || at == 0 {
            return Err(status);
        }
        core::ptr::write_bytes(at as *mut u8, 0, pages * 4096);
        Ok(Pages { at, len: pages * 4096 })
    }
}

impl Dma for Pages {
    fn phys(&self) -> u64 {
        self.at
    }
    fn len(&self) -> usize {
        self.len
    }
    fn write(&mut self, at: usize, bytes: &[u8]) {
        if at.checked_add(bytes.len()).is_some_and(|end| end <= self.len) {
            // SAFETY: inside the pages allocated in `below_4g`, which nothing else uses.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.at as *mut u8).add(at), bytes.len()) };
        }
    }
}

/// The report's lines about FWSEC: the plan always, and the run when `go`.
///
/// # Safety
/// Boot services must still run.
pub unsafe fn section(bs: &efi::BootServices, card: &PciDevice, rom: &[u8], go: bool) -> String {
    let mut io = match gpu::Registers::of(card) {
        Ok(io) => io,
        Err(why) => return format!("  {why}\n"),
    };
    let mut out = String::new();
    let memory = match Pages::below_4g(bs, 128 * 1024) {
        Ok(pages) => Some(pages),
        Err(status) => {
            out += &format!("  No memory below 4 GiB for the card to read from (the firmware said {status:#x}).\n");
            None
        }
    };
    for line in falcon::plan(&mut io, rom, memory.as_ref().map(|m| (m.phys(), m.len()))) {
        out += &format!("  {line}\n");
    }
    let Some(mut memory) = memory else { return out };
    if !go {
        return out + &format!("  Not run: VO runs FWSEC only when \\{GO} is on the boot disk (scripts/usb.ps1 -Fwsec).\n");
    }
    out += &format!("  \\{GO} is on the boot disk: running FWSEC.\n");
    // The card must be allowed to read memory (bus master, bit 2) and to answer at its
    // windows (bit 1); its interrupt line stays off (bit 10): nothing here handles one.
    let command = hw::Config.read32(card.bus, card.device, card.function, 0x04);
    hw::Config.write32(card.bus, card.device, card.function, 0x04, command & 0xFFFF | 0x406);
    out += &format!("  PCI command register {:#06x} -> {:#06x} (memory, bus master, interrupt line off).\n", command & 0xFFFF, command & 0xFFFF | 0x406);
    let mut clock = Tsc::measured(bs);
    out += &format!("  The processor's clock: {} cycles a microsecond.\n", clock.per_micro);
    match falcon::run_fwsec_frts(&mut io, &mut clock, &mut memory, rom) {
        Ok(done) => {
            out += "  FWSEC RAN AND SUCCEEDED.\n";
            out += &format!("  FRTS region {:#x} to {:#x}; the card's protected region (WPR2) registers: lo {:#010x}, hi {:#010x}.\n", done.layout.frts.start, done.layout.frts.end, done.wpr2.lo, done.wpr2.hi);
            out += &format!("  {} code and {} data blocks moved; mailboxes {:#010x} {:#010x}; FRTS status {:#010x}; {} ms.\n", done.code_blocks, done.data_blocks, done.mailbox0, done.mailbox1, done.frts_status, clock.micros() / 1000);
        }
        Err(why) => out += &format!("  FWSEC DID NOT SUCCEED: {why}\n  ({} ms after the start. The card is as that step left it; switching the machine off and on resets it.)\n", clock.micros() / 1000),
    }
    out += "  The card's state after it:\n";
    out + &gpu::state(card)
}
