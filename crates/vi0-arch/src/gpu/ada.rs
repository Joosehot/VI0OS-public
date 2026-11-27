//! Ada Lovelace (AD102 to AD107: the RTX 4000 cards). The generation VO's driver was
//! first written on: every number here has been used on a real RTX 4070 (AD104).
//!
//! The numbers come from the Linux nouveau driver's table for these chips
//! (nvkm/subdev/gsp/rm/ad10x.c) and its code for this generation; docs/GPU.md says
//! what was seen on the card.
use super::{Boot, Classes, Firmware, Generation, Instructions, Qmd, Registers};

pub const ADA: Generation = Generation {
    name: "Ada",
    architecture: 0x190,
    boot: Boot::FwsecThenBooter,
    firmware: Firmware { version: "535.113.01", folder: "ad104", signature_section: ".fwsignature_ad10x" },
    classes: Classes {
        // FERMI_VASPACE_A
        address_space: 0x90F1,
        // AMPERE_CHANNEL_GPFIFO_A and AMPERE_DMA_COPY_B: Ada keeps Ampere's.
        channel: 0xC56F,
        copy: 0xC7B5,
        // ADA_A and ADA_COMPUTE_A
        threed: 0xC997,
        compute: 0xC9C0,
    },
    qmd: Qmd::V03_00,
    instructions: Instructions::Sm70,
    registers: Registers { doorbell: 0x00BB_0090, tlb_flush: [0x00B8_30A0, 0x00B8_30A4, 0x00B8_30B0], gsp: 0x0011_0000, sec2: 0x0084_0000 },
};
