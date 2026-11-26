//! First contact with an NVIDIA GPU: who it is. The first register behind BAR0
//! (NV_PMC_BOOT_0) names the chip, and from the chip follows how it must be
//! brought up. No driver yet: this is what `gpu` prints on bare metal.
//!
//! The fields are NVIDIA's (open-gpu-kernel-modules, nv_ref.h) and the decoding is
//! the one the Linux nouveau driver uses; docs/GPU.md has the sources.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

pub const VENDOR: u16 = 0x10DE;
/// NV_PMC_BOOT_0, at the start of BAR0.
pub const BOOT_0: u64 = 0x0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chip {
    /// Bits 20..29 of BOOT_0: 0x194 is AD104.
    pub chipset: u16,
    /// Bits 0..8: the revision, major in the upper four bits.
    pub revision: u8,
}

/// The chip a BOOT_0 value names; None for what a register that is not there reads as.
pub fn chip(boot0: u32) -> Option<Chip> {
    if boot0 == 0 || boot0 == 0xFFFF_FFFF {
        return None;
    }
    Some(Chip { chipset: ((boot0 >> 20) & 0x1FF) as u16, revision: boot0 as u8 })
}

impl Chip {
    /// The generation, from the chipset's upper digits (the architecture field).
    /// VO names only the one it has a card of.
    pub fn family(&self) -> &'static str {
        match self.chipset & 0x1F0 {
            0x190 => "Ada Lovelace",
            _ => "a generation VO does not know",
        }
    }

    /// NVIDIA's name for the chip, where VO knows it: so far the one in the RTX 4070.
    pub fn name(&self) -> Option<&'static str> {
        (self.chipset == 0x194).then_some("AD104")
    }

    /// An Ada chip does nothing until NVIDIA's signed GSP firmware runs on its GSP
    /// processor: there is no way round it (nouveau has none either).
    pub fn needs_firmware(&self) -> bool {
        self.chipset & 0x1F0 == 0x190
    }
}

/// The card's name for the PCI device ids of the RTX 4070 family (from the table in
/// NVIDIA's open-gpu-kernel-modules README). The id does not say which chip is
/// inside: BOOT_0 does.
pub fn card_name(device_id: u16) -> Option<&'static str> {
    Some(match device_id {
        0x2786 | 0x2709 => "GeForce RTX 4070",
        0x2783 => "GeForce RTX 4070 SUPER",
        0x2782 => "GeForce RTX 4070 Ti",
        0x2689 | 0x2705 => "GeForce RTX 4070 Ti SUPER",
        0x2820 | 0x2860 => "GeForce RTX 4070 Laptop GPU",
        _ => return None,
    })
}

/// What each memory window of an NVIDIA card is for, by its BAR register.
pub fn bar_purpose(bar: usize) -> &'static str {
    match bar {
        0 => "registers",
        1 => "window onto VRAM, through the GPU's page tables",
        3 => "window onto instance memory",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_the_chip() {
        // Chipset 0x194, revision A1: the fields of BOOT_0 put together by hand.
        let c = chip(0x194 << 20 | 0xA1).unwrap();
        assert_eq!((c.chipset, c.revision, c.family(), c.name()), (0x194, 0xA1, "Ada Lovelace", Some("AD104")));
        assert!(c.needs_firmware());
        let other = chip(0x168 << 20 | 0xA1).unwrap();
        assert_eq!((other.chipset, other.name(), other.needs_firmware()), (0x168, None, false));
        assert_eq!((card_name(0x2786), card_name(0x2783), card_name(0x1234)), (Some("GeForce RTX 4070"), Some("GeForce RTX 4070 SUPER"), None));
        assert_eq!((bar_purpose(0), bar_purpose(2)), ("registers", ""));
    }

    #[test]
    fn a_register_that_is_not_there() {
        assert_eq!((chip(0), chip(0xFFFF_FFFF)), (None, None));
    }
}
