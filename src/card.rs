//! `vi0os card`: the NVIDIA card through VO's own Windows driver (windrv/, loaded
//! as `\\.\VoGpu`), driven by the same driver code the bare-metal kernel uses
//! (`vi0_arch`). Windows lets only kernel code touch a device's registers; the
//! driver does the touching, and everything it is told comes from here.
//!
//!   vi0os card               what the card says of itself: its state registers, its
//!                            ROM, and what running FWSEC on it would do. Reads only,
//!                            except that a hidden ROM is shown while it is read.
//!   vi0os card fwsec --yes   runs FWSEC on the card's GSP processor. NVIDIA's own
//!                            driver must not be using the card (docs/WINDRV.md).
use std::fmt::Write as _;
use std::time::Instant;
use vi0_arch::falcon::{self, Clock, Dma};
use vi0_arch::nvidia::{self, Mmio};
use vi0_arch::vbios;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{CreateFileW, OPEN_EXISTING};
use windows_sys::Win32::System::IO::DeviceIoControl;

type R<T> = Result<T, String>;

/// The driver's one request code and its operations (windrv/src/main.rs).
const IOCTL: u32 = 0x22 << 16 | 3 << 14 | 0x800 << 2;
const OP_INFO: u32 = 0;
const OP_READ32: u32 = 1;
const OP_WRITE32: u32 = 2;
const OP_CONFIG_READ32: u32 = 4;
const OP_CONFIG_WRITE32: u32 = 5;
const OP_DMA_WRITE: u32 = 6;

/// What the driver found when it loaded.
#[derive(Debug, Clone, Copy)]
pub struct Info {
    pub bus: u32,
    pub device: u32,
    pub function: u32,
    pub device_id: u32,
    pub bar0_physical: u64,
    pub dma_physical: u64,
    pub dma_len: u64,
}

pub struct Card {
    handle: HANDLE,
    pub info: Info,
    /// The first request the driver refused, if any: a register read has nowhere else to say so.
    failed: std::cell::RefCell<Option<String>>,
}

impl Drop for Card {
    fn drop(&mut self) {
        // SAFETY: opened in `open`, closed once.
        unsafe { CloseHandle(self.handle) };
    }
}

impl Card {
    pub fn open() -> R<Card> {
        let name: Vec<u16> = "\\\\.\\VoGpu".encode_utf16().chain([0]).collect();
        // SAFETY: a name that ends in a zero; the other arguments are plain values.
        let handle = unsafe { CreateFileW(name.as_ptr(), GENERIC_READ | GENERIC_WRITE, 0, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut()) };
        if handle == INVALID_HANDLE_VALUE {
            // SAFETY: reads this thread's last error.
            return Err(match unsafe { GetLastError() } {
                2 => "VO's driver is not loaded (there is no \\\\.\\VoGpu). docs/WINDRV.md tells how to load it.".into(),
                5 => "Windows refused access to VO's driver: run this as administrator.".into(),
                code => format!("VO's driver could not be opened (Windows error {code})."),
            });
        }
        let mut card = Card { handle, info: Info { bus: 0, device: 0, function: 0, device_id: 0, bar0_physical: 0, dma_physical: 0, dma_len: 0 }, failed: Default::default() };
        let mut raw = [0u8; 48];
        card.call(OP_INFO, 0, 0, &[], &mut raw)?;
        let u32_at = |at: usize| u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
        if u32_at(0) != 1 {
            return Err(format!("VO's driver speaks version {} of its requests, this program version 1: build and load them together.", u32_at(0)));
        }
        card.info = Info { bus: u32_at(4), device: u32_at(8) & 0x1F, function: u32_at(8) >> 5, device_id: u32_at(12), bar0_physical: u64_at(16), dma_physical: u64_at(32), dma_len: u64_at(40) };
        Ok(card)
    }

    /// One request: the operation, where, a value, bytes to write after them; the answer into `out`.
    fn call(&self, op: u32, at: u32, value: u64, extra: &[u8], out: &mut [u8]) -> R<usize> {
        let mut request = Vec::with_capacity(16 + extra.len());
        request.extend_from_slice(&op.to_le_bytes());
        request.extend_from_slice(&at.to_le_bytes());
        request.extend_from_slice(&value.to_le_bytes());
        request.extend_from_slice(extra);
        let mut got = 0u32;
        // SAFETY: both buffers live through the call, with their true lengths.
        let ok = unsafe { DeviceIoControl(self.handle, IOCTL, request.as_ptr().cast(), request.len() as u32, out.as_mut_ptr().cast(), out.len() as u32, &mut got, std::ptr::null_mut()) };
        if ok == 0 {
            // SAFETY: reads this thread's last error.
            return Err(format!("VO's driver refused request {op} at {at:#x} (Windows error {})", unsafe { GetLastError() }));
        }
        Ok(got as usize)
    }

    fn word(&self, op: u32, at: u32) -> u32 {
        let mut out = [0u8; 4];
        match self.call(op, at, 0, &[], &mut out) {
            Ok(4) => u32::from_le_bytes(out),
            Ok(n) => {
                self.failed.borrow_mut().get_or_insert(format!("request {op} at {at:#x} answered {n} bytes"));
                0xFFFF_FFFF
            }
            Err(e) => {
                self.failed.borrow_mut().get_or_insert(e);
                0xFFFF_FFFF
            }
        }
    }

    fn put(&self, op: u32, at: u32, value: u64, extra: &[u8]) {
        if let Err(e) = self.call(op, at, value, extra, &mut []) {
            self.failed.borrow_mut().get_or_insert(e);
        }
    }

    pub fn config_read(&self, at: u32) -> u32 {
        self.word(OP_CONFIG_READ32, at)
    }

    pub fn config_write(&self, at: u32, value: u32) {
        self.put(OP_CONFIG_WRITE32, at, value as u64, &[]);
    }

    /// Err with the first request the driver refused since the last check.
    fn check(&self) -> R<()> {
        match self.failed.borrow_mut().take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// The card's registers.
struct Registers<'a>(&'a Card);

impl Mmio for Registers<'_> {
    fn read32(&mut self, offset: u32) -> u32 {
        self.0.word(OP_READ32, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.0.put(OP_WRITE32, offset, value as u64, &[]);
    }
}

/// The driver's memory that the card reads from.
struct Memory<'a>(&'a Card);

impl Dma for Memory<'_> {
    fn phys(&self) -> u64 {
        self.0.info.dma_physical
    }
    fn len(&self) -> usize {
        self.0.info.dma_len as usize
    }
    fn write(&mut self, at: usize, bytes: &[u8]) {
        for (i, piece) in bytes.chunks(32 * 1024).enumerate() {
            self.0.put(OP_DMA_WRITE, (at + i * 32 * 1024) as u32, 0, piece);
        }
    }
}

struct Time(Instant);

impl Clock for Time {
    fn micros(&mut self) -> u64 {
        self.0.elapsed().as_micros() as u64
    }
}

/// The card's state registers and fuses, as the bare-metal boot report prints them.
fn state(io: &mut impl Mmio) -> String {
    let mut out = String::new();
    for (at, name, tells) in nvidia::STATE {
        let value = io.read32(*at);
        let tells = if tells.is_empty() { String::new() } else { format!("   ({tells})") };
        let _ = writeln!(out, "  {at:#08x}  {value:#010x}  {name}{tells}");
    }
    for (at, name) in [(nvidia::FUSE_GSP_VERSIONS, "GSP"), (nvidia::FUSE_SEC2_VERSIONS, "SEC2")] {
        let values: Vec<String> = (0..nvidia::FUSE_COUNT).map(|i| format!("{:x}", io.read32(at + 4 * i))).collect();
        let _ = writeln!(out, "  {at:#08x}  fuses, {name} firmware versions 1..16: {}", values.join(" "));
    }
    out
}

pub fn run(args: &[String]) -> R<()> {
    let card = Card::open()?;
    let i = card.info;
    let mut text = String::new();
    let name = nvidia::card_name(i.device_id as u16).unwrap_or("an NVIDIA card VO does not know");
    let _ = writeln!(text, "{name} (10de:{:04x}) at {:02x}:{:02x}.{}, through VO's own driver", i.device_id, i.bus, i.device, i.function);
    let _ = writeln!(text, "  registers (BAR0) at {:#x}; {} KiB the card can read from at {:#x}", i.bar0_physical, i.dma_len / 1024, i.dma_physical);
    let command = card.config_read(0x04);
    let _ = writeln!(text, "  PCI command register {:#06x} (memory {}, bus master {})", command & 0xFFFF, if command & 2 != 0 { "on" } else { "off" }, if command & 4 != 0 { "on" } else { "off" });
    let mut io = Registers(&card);
    let _ = writeln!(text, "\nThe card's state (register offset, value, name)\n{}", state(&mut io));
    card.check()?;

    let rom = nvidia::read_rom(&mut io);
    card.check()?;
    let _ = writeln!(text, "The card's ROM\n  {} bytes read from its registers at {:#x}.", rom.bytes.len(), nvidia::PROM);
    if rom.was_hidden {
        let _ = writeln!(text, "  The ROM was hidden; VO showed it for the read and hid it again.");
    }
    for line in vbios::describe(&rom.bytes) {
        let _ = writeln!(text, "  {line}");
    }
    let _ = writeln!(text, "\nFWSEC, the first program to run on the card");
    for line in falcon::plan(&mut io, &rom.bytes, Some((i.dma_physical, i.dma_len as usize))) {
        let _ = writeln!(text, "  {line}");
    }
    card.check()?;

    if args.first().map(String::as_str) == Some("fwsec") {
        if !args.iter().any(|a| a == "--yes") {
            let _ = writeln!(text, "  Not run: `vi0os card fwsec --yes` runs it. NVIDIA's own driver must not be using the card.");
        } else {
            card.config_write(0x04, command & 0xFFFF | 0x406);
            let _ = writeln!(text, "  PCI command register -> {:#06x} (memory, bus master, interrupt line off). Running FWSEC.", command & 0xFFFF | 0x406);
            let mut clock = Time(Instant::now());
            match falcon::run_fwsec_frts(&mut io, &mut clock, &mut Memory(&card), &rom.bytes) {
                Ok(done) => {
                    let _ = writeln!(text, "  FWSEC RAN AND SUCCEEDED.");
                    let _ = writeln!(text, "  FRTS region {:#x} to {:#x}; WPR2 registers: lo {:#010x}, hi {:#010x}.", done.layout.frts.start, done.layout.frts.end, done.wpr2.lo, done.wpr2.hi);
                    let _ = writeln!(text, "  {} code and {} data blocks moved; mailboxes {:#010x} {:#010x}; FRTS status {:#010x}; {} ms.", done.code_blocks, done.data_blocks, done.mailbox0, done.mailbox1, done.frts_status, clock.micros() / 1000);
                }
                Err(why) => {
                    let _ = writeln!(text, "  FWSEC DID NOT SUCCEED: {why}");
                }
            }
            if let Err(e) = card.check() {
                let _ = writeln!(text, "  A request to VO's driver failed on the way: {e}");
            }
            let _ = writeln!(text, "  The card's state after it:\n{}", state(&mut io));
        }
    }
    print!("{text}");
    // Kept beside the other findings from the real machine (logs/ is not in the repository).
    let dir = std::path::Path::new("logs").join("hw");
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(dir.join("REPORT-windows.txt"), &text);
        let _ = std::fs::write(dir.join("VBIOS-registers.rom"), &rom.bytes);
        println!("Saved in {}: REPORT-windows.txt and VBIOS-registers.rom.", dir.display());
    }
    Ok(())
}
