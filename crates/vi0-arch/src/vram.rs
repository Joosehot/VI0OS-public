//! VRAM through the BAR0 window, as nouveau's nv50_instobj_rd32_slow and
//! nv50_instobj_wr32_slow (`instmem/nv50.c`) use it: register 0x001700 takes
//! bits 16.. of the window's base (nv50_instmem_set_bar0_window_addr), and the
//! chosen 1 MiB part of VRAM shows at 0x700000.

use alloc::vec::Vec;
use core::fmt;

/// The register that chooses the part of VRAM that shows (base >> 16).
pub const WINDOW_SELECT: u32 = 0x001700;
/// Where the chosen part shows in BAR0.
pub const WINDOW: u32 = 0x700000;
/// The bits of an address that choose the part (0xffffff00000ULL in nv50.c).
pub const BASE_MASK: u64 = 0xfff_fff0_0000;
/// The bits of an address inside the part (0x000000fffffULL in nv50.c).
pub const OFFSET_MASK: u64 = 0xf_ffff;
/// The first address the window cannot reach: 44 bits.
pub const LIMIT: u64 = 1 << 44;

/// What was wrong with an access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unaligned { address: u64 },
    BadLength { len: usize },
    OutOfReach { address: u64, len: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Unaligned { address } => {
                write!(f, "the VRAM address {address:#x} is not on a 4-byte step")
            }
            Error::BadLength { len } => {
                write!(f, "the length {len} is not a whole number of 32-bit words")
            }
            Error::OutOfReach { address, len } => write!(
                f,
                "{len} bytes at VRAM address {address:#x} reach past {LIMIT:#x}, beyond what register 0x001700 can choose"
            ),
        }
    }
}

/// The sliding window; remembers the base it last chose (None: unknown).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    base: Option<u64>,
}

impl Default for Window {
    fn default() -> Window {
        Window::new()
    }
}

fn check(address: u64, len: usize) -> Result<(), Error> {
    if address % 4 != 0 {
        return Err(Error::Unaligned { address });
    }
    if len % 4 != 0 {
        return Err(Error::BadLength { len });
    }
    match address.checked_add(len as u64) {
        Some(end) if end <= LIMIT => Ok(()),
        _ => Err(Error::OutOfReach { address, len }),
    }
}

impl Window {
    pub fn new() -> Window {
        Window { base: None }
    }

    /// Call after anything else may have moved the window.
    pub fn forget(&mut self) {
        self.base = None;
    }

    /// Points the window at `address` (already checked) and returns its BAR0 offset.
    fn place(&mut self, io: &mut impl crate::nvidia::Mmio, address: u64) -> u32 {
        let base = address & BASE_MASK;
        if self.base != Some(base) {
            io.write32(WINDOW_SELECT, (base >> 16) as u32);
            self.base = Some(base);
        }
        WINDOW + (address & OFFSET_MASK) as u32
    }

    pub fn read32(&mut self, io: &mut impl crate::nvidia::Mmio, address: u64) -> Result<u32, Error> {
        check(address, 4)?;
        let at = self.place(io, address);
        Ok(io.read32(at))
    }

    pub fn write32(&mut self, io: &mut impl crate::nvidia::Mmio, address: u64, value: u32) -> Result<(), Error> {
        check(address, 4)?;
        let at = self.place(io, address);
        io.write32(at, value);
        Ok(())
    }

    pub fn write(&mut self, io: &mut impl crate::nvidia::Mmio, address: u64, bytes: &[u8]) -> Result<(), Error> {
        check(address, bytes.len())?;
        for (i, w) in bytes.chunks_exact(4).enumerate() {
            let at = self.place(io, address + 4 * i as u64);
            io.write32(at, u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
        Ok(())
    }

    pub fn read(&mut self, io: &mut impl crate::nvidia::Mmio, address: u64, len: usize) -> Result<Vec<u8>, Error> {
        check(address, len)?;
        let mut v = Vec::with_capacity(len);
        for i in 0..(len / 4) as u64 {
            let at = self.place(io, address + 4 * i);
            v.extend_from_slice(&io.read32(at).to_le_bytes());
        }
        Ok(v)
    }
}
