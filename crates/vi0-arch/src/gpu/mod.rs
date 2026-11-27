//! One place for what differs between NVIDIA's GPU generations.
//!
//! VO's driver is meant to run every CUDA-capable NVIDIA card one day, not only the
//! one it was first written on. The driver's core (the message queues, RPC, the RM
//! requests, page-table building, channels, the pushbuffer) is the same for all of
//! them; what changes with the generation is a list of numbers and a few choices:
//! which firmware and how it is started, the class numbers, the launch descriptor's
//! version, the instruction set, some register offsets. Each generation is one
//! `Generation` value in a module of its own (`ada`), and the core asks it instead of
//! naming a number itself. Adding a generation is adding such a module and whatever
//! variants the choices below still lack.
//!
//! Today only Ada is here, and not all of the core asks yet: the modules written
//! before this one still name Ada's numbers themselves (ARCHITECTURE.md, section 10,
//! lists which). A test holds this table and those modules to the same values.
pub mod ada;

/// How a generation's firmware is brought up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boot {
    /// FWSEC from the card's ROM on the GSP, then NVIDIA's booter on SEC2 loads GSP-RM
    /// (Turing to Ada).
    FwsecThenBooter,
}

/// The launch descriptor (QMD) a generation's compute class takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qmd {
    /// Version 03_00: Ampere and Ada.
    V03_00,
}

/// The instruction set a generation's kernels are encoded in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instructions {
    /// 128-bit instructions as Mesa's NAK encodes them for SM70 and later (Turing on).
    Sm70,
}

/// The class numbers RM objects are made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Classes {
    pub address_space: u32,
    pub channel: u32,
    pub copy: u32,
    pub threed: u32,
    pub compute: u32,
}

/// The firmware a generation runs, by NVIDIA's file names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Firmware {
    pub version: &'static str,
    /// The folder under `nvidia/` in linux-firmware.
    pub folder: &'static str,
    /// The section of the GSP image that holds this generation's signature.
    pub signature_section: &'static str,
}

/// Register offsets from BAR0 that differ between generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registers {
    /// The doorbell that tells the card a channel has work.
    pub doorbell: u32,
    /// The translation-cache flush: page directory low and high, and control.
    pub tlb_flush: [u32; 3],
    /// Where the GSP's and SEC2's own registers start.
    pub gsp: u32,
    pub sec2: u32,
}

/// Everything generation-specific, in one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation {
    pub name: &'static str,
    /// The architecture field of NV_PMC_BOOT_0's chipset (its upper digits).
    pub architecture: u16,
    pub boot: Boot,
    pub firmware: Firmware,
    pub classes: Classes,
    pub qmd: Qmd,
    pub instructions: Instructions,
    pub registers: Registers,
}

/// Every generation VO knows.
pub const ALL: &[&Generation] = &[&ada::ADA];

/// The generation of the chip a BOOT_0 value names; None for one VO has no module for.
pub fn of(boot0: u32) -> Option<&'static Generation> {
    let chip = crate::nvidia::chip(boot0)?;
    ALL.iter().copied().find(|g| chip.chipset & 0x1F0 == g.architecture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rtx_4070_is_ada() {
        let g = of(0x1940_00A1).expect("AD104");
        assert_eq!((g.name, g.qmd, g.instructions, g.boot), ("Ada", Qmd::V03_00, Instructions::Sm70, Boot::FwsecThenBooter));
        // A Turing chipset, and no chip at all: no module yet.
        assert_eq!((of(0x168 << 20 | 0xA1), of(0), of(0xFFFF_FFFF)), (None, None, None));
    }

    /// The modules written before this table name the same numbers themselves: both must agree.
    #[test]
    fn the_table_and_the_older_modules_agree() {
        let g = &ada::ADA;
        assert_eq!(g.classes.address_space, crate::vaspace::FERMI_VASPACE_A);
        assert_eq!(g.classes.channel, crate::chanalloc::AMPERE_CHANNEL_GPFIFO_A);
        assert_eq!(g.classes.copy, crate::cecopy::AMPERE_DMA_COPY_B);
        assert_eq!(g.classes.threed, crate::grobjects::ADA_A);
        assert_eq!(g.classes.compute, crate::grobjects::ADA_COMPUTE_A);
        assert_eq!(g.registers.doorbell, crate::chansubmit::DOORBELL);
        assert_eq!((g.registers.gsp, g.registers.sec2), (crate::nvidia::GSP, crate::nvidia::SEC2));
        assert_eq!(g.firmware.signature_section, crate::gspfw::SIGNATURE_SECTION_AD10X);
    }
}
