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

/// The card's registers behind BAR0, by their offset.
pub trait Mmio {
    fn read32(&mut self, offset: u32) -> u32;
    fn write32(&mut self, offset: u32, value: u32);
}

/// Where the card shows its own ROM (the VBIOS) among its registers, and how much of
/// it the Linux nouveau driver reads there (shadowrom.c).
pub const PROM: u32 = 0x30_0000;
pub const PROM_LEN: usize = 0x10_0000;
/// The card's copy of its PCI configuration register 0x50. While bit 0 is set the
/// ROM is hidden; nouveau clears it before it reads (nvkm_pci_rom_shadow).
pub const ROM_SHADOW: u32 = 0x08_8050;

/// The ROM as it was read from the card.
pub struct Rom {
    pub bytes: Vec<u8>,
    /// The first ROM image's place in `bytes`; None when nothing in them looks like one.
    pub image: Option<usize>,
    /// The ROM was hidden and had to be shown first (and was hidden again afterwards).
    pub was_hidden: bool,
}

/// Where the first ROM image starts: the signature 55 AA on a 512-byte step, with a
/// pointer at 0x18 to a four-letter structure name ("PCIR" and NVIDIA's own).
pub fn rom_image(bytes: &[u8]) -> Option<usize> {
    (0..bytes.len()).step_by(512).find(|&at| {
        let Some(head) = bytes.get(at..at + 0x1A) else { return false };
        let pcir = at + u16::from_le_bytes([head[0x18], head[0x19]]) as usize;
        head[0] == 0x55 && head[1] == 0xAA && bytes.get(pcir..pcir + 4).is_some_and(|name| name.iter().all(u8::is_ascii_uppercase))
    })
}

/// Reads the card's ROM through its registers. The ROM is read as the card shows it
/// first; only when no image is there is the hiding bit cleared, the ROM read again,
/// and the bit put back as it was.
pub fn read_rom(io: &mut impl Mmio) -> Rom {
    let read = |io: &mut dyn Mmio| {
        let mut bytes = Vec::with_capacity(PROM_LEN);
        for at in (0..PROM_LEN as u32).step_by(4) {
            bytes.extend_from_slice(&io.read32(PROM + at).to_le_bytes());
        }
        bytes
    };
    let bytes = read(io);
    if let Some(image) = rom_image(&bytes) {
        return Rom { bytes, image: Some(image), was_hidden: false };
    }
    let shadow = io.read32(ROM_SHADOW);
    if shadow & 1 == 0 || shadow == 0xFFFF_FFFF {
        return Rom { bytes, image: None, was_hidden: false };
    }
    io.write32(ROM_SHADOW, shadow & !1);
    let bytes = read(io);
    io.write32(ROM_SHADOW, shadow);
    Rom { image: rom_image(&bytes), bytes, was_hidden: true }
}

/// The card's two processors that the boot runs on, by where their registers start.
pub const GSP: u32 = 0x11_0000;
pub const SEC2: u32 = 0x84_0000;

/// Registers that tell how far the card has come in starting itself: offset, NVIDIA's
/// name, what it tells. They are only read. The offsets are the ones Linux's
/// nova-core lists for this generation (regs.rs, fb/regs.rs, falcon/gsp.rs, falcon/sec2.rs).
pub const STATE: &[(u32, &str, &str)] = &[
    (0x00_0000, "NV_PMC_BOOT_0", "who the chip is"),
    (ROM_SHADOW, "PCI configuration 0x50", "bit 0 set: the ROM is hidden"),
    (GFW_BOOT_MASK, "PGC6 scratch group 05, privilege mask", "bit 0 set: the host may read the next register"),
    (GFW_BOOT, "PGC6 scratch group 05 (GFW boot)", "low byte 0xFF: the card's own start-up firmware has finished"),
    (USABLE_FB_MB, "PGC6 scratch group 42", "usable VRAM in MiB, once the firmware has said"),
    (0x10_0CE0, "NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE", "the size of VRAM, packed"),
    (0x1F_A824, "NV_PFB_PRI_MMU_WPR2_ADDR_LO", "where the protected region starts; zero until FWSEC has made it"),
    (0x1F_A828, "NV_PFB_PRI_MMU_WPR2_ADDR_HI", "where the protected region ends"),
    (GSP + 0x040, "GSP mailbox 0", ""),
    (GSP + 0x044, "GSP mailbox 1", ""),
    (GSP + 0x0F4, "GSP HWCFG2", "bit 10: has a RISC-V core; bit 12: still clearing its memory; bit 31: reset done"),
    (GSP + 0x100, "GSP CPUCTL", "bit 4: halted"),
    (GSP + 0x12C, "GSP HWCFG1", "core revision and security model"),
    (GSP + 0x1388, "GSP RISC-V CPUCTL", "bit 7: the RISC-V core is running"),
    (SEC2 + 0x040, "SEC2 mailbox 0", ""),
    (SEC2 + 0x044, "SEC2 mailbox 1", ""),
    (SEC2 + 0x0F4, "SEC2 HWCFG2", ""),
    (SEC2 + 0x100, "SEC2 CPUCTL", "bit 4: halted"),
    (SEC2 + 0x12C, "SEC2 HWCFG1", ""),
];
pub const GFW_BOOT: u32 = 0x11_8234;
/// Bit 0 set: the host may read `GFW_BOOT` (NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK).
pub const GFW_BOOT_MASK: u32 = 0x11_8128;
/// Usable VRAM in MiB, written by the card's start-up firmware (NV_USABLE_FB_SIZE_IN_MB).
pub const USABLE_FB_MB: u32 = 0x11_83A4;
/// The fuses that say which firmware versions the card still accepts: sixteen
/// registers each, one per firmware id.
pub const FUSE_SEC2_VERSIONS: u32 = 0x82_4140;
pub const FUSE_GSP_VERSIONS: u32 = 0x82_41C0;
pub const FUSE_COUNT: u32 = 16;

/// True when the card's own start-up firmware has finished (what a driver waits for first).
pub fn gfw_boot_done(scratch: u32) -> bool {
    scratch & 0xFF == 0xFF && scratch != 0xFFFF_FFFF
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
    fn the_state_registers() {
        // Every one lies inside BAR0 (16 MiB) on a 4-byte step, and none is listed twice.
        for (i, (at, name, _)) in STATE.iter().enumerate() {
            assert!(*at < 16 << 20 && at % 4 == 0 && !name.is_empty());
            assert!(STATE[..i].iter().all(|other| other.0 != *at), "{name}");
        }
        assert_eq!((gfw_boot_done(0x0000_00FF), gfw_boot_done(0x0000_0012), gfw_boot_done(0xFFFF_FFFF)), (true, false, false));
    }

    #[test]
    fn a_register_that_is_not_there() {
        assert_eq!((chip(0), chip(0xFFFF_FFFF)), (None, None));
    }

    /// A card whose ROM shows only while bit 0 of the shadow register is clear.
    struct Card {
        rom: Vec<u8>,
        shadow: u32,
        writes: Vec<(u32, u32)>,
    }

    impl Mmio for Card {
        fn read32(&mut self, offset: u32) -> u32 {
            if offset == ROM_SHADOW {
                return self.shadow;
            }
            let at = (offset - PROM) as usize;
            match (self.shadow & 1, self.rom.get(at..at + 4)) {
                (0, Some(b)) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                _ => 0xFFFF_FFFF,
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            assert_eq!(offset, ROM_SHADOW);
            self.shadow = value;
            self.writes.push((offset, value));
        }
    }

    /// A ROM with one image header at `at`.
    fn rom(at: usize) -> Vec<u8> {
        let mut rom = vec![0u8; PROM_LEN];
        rom[at..at + 2].copy_from_slice(&[0x55, 0xAA]);
        rom[at + 0x18] = 0x40;
        rom[at + 0x40..at + 0x44].copy_from_slice(b"PCIR");
        rom
    }

    #[test]
    fn reads_a_rom_that_shows() {
        let mut card = Card { rom: rom(0x1400), shadow: 0x10, writes: Vec::new() };
        let got = read_rom(&mut card);
        assert_eq!((got.bytes.len(), got.image, got.was_hidden), (PROM_LEN, Some(0x1400), false));
        assert!(got.bytes == card.rom && card.writes.is_empty());
    }

    #[test]
    fn shows_a_hidden_rom_and_hides_it_again() {
        let mut card = Card { rom: rom(0), shadow: 0x11, writes: Vec::new() };
        let got = read_rom(&mut card);
        assert_eq!((got.image, got.was_hidden), (Some(0), true));
        assert_eq!(card.writes, [(ROM_SHADOW, 0x10), (ROM_SHADOW, 0x11)]);
    }

    #[test]
    fn a_card_with_no_rom_to_show() {
        // Nothing answers: every register reads as ones, and nothing is written.
        let mut card = Card { rom: Vec::new(), shadow: 0xFFFF_FFFF, writes: Vec::new() };
        let got = read_rom(&mut card);
        assert_eq!((got.image, got.was_hidden, card.writes.len()), (None, false, 0));
        // 55 AA alone is not an image.
        let mut bytes = vec![0u8; 2048];
        bytes[512..514].copy_from_slice(&[0x55, 0xAA]);
        assert_eq!((rom_image(&bytes), rom_image(&[]), rom_image(&[0x55, 0xAA])), (None, None, None));
    }
}
