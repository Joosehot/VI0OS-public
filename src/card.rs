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
//!   vi0os card boot --yes    starts NVIDIA's GSP firmware on the card: FWSEC first if it
//!                            has not run since power-on, then the firmware into the
//!                            card-readable memory, the booter on SEC2, and the
//!                            conversation until the firmware says it is ready. Every
//!                            step is written to logs\hw\boot.txt as it happens, and the
//!                            first step that fails ends the run. Nothing is retried.
use std::fmt::Write as _;
use std::time::Instant;
use vi0_arch::falcon::{self, Clock, Dma, Falcon};
use vi0_arch::{cecopy, chanalloc, chanmem, chansession, chansubmit, fifoinfo, pushbuf};
use vi0_arch::{dispatch, grinfo, grobjects, grpromote, grsession, qmd, sm70};
use vi0_arch::{booter, bootloop, bootmem, gmmu, gspcore, rmalloc, rmctrl, rmobjects, rmsession, rpc, sequencer, staticinfo, sysinfo, vaspace, vmsession, vram};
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
const OP_DMA_READ: u32 = 7;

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

/// The run's log: every line to the screen and to a file, written through at once, so
/// that what a hang or a blue screen leaves behind says how far the run came.
struct Log(Option<std::fs::File>);

impl Log {
    fn open(name: &str) -> Log {
        let dir = std::path::Path::new("logs").join("hw");
        let _ = std::fs::create_dir_all(&dir);
        Log(std::fs::File::create(dir.join(name)).ok())
    }
    fn say(&mut self, line: &str) {
        use std::io::Write as _;
        println!("{line}");
        if let Some(f) = &mut self.0 {
            let _ = writeln!(f, "{line}");
            let _ = f.sync_data();
        }
    }
}

/// The block of memory shared with the firmware, as this program sees it. The block
/// lives in the driver's memory, so it is fetched before each use and what this side
/// changed in it is written back, changed bytes only: the firmware writes the same
/// block at the same time, and writing all of it back would undo that.
struct Session<'a> {
    card: &'a Card,
    at: usize,
    local: Vec<u8>,
    fetched: Vec<u8>,
    began: Instant,
    boot0: u32,
    /// Where the libos arguments are, and the bootloader's application version: the
    /// firmware's sequencer program has the host give them to the GSP again.
    libos_address: u64,
    app_version: u32,
    /// What the sequencer's commands did, in order, for the log (shared with `Traced`).
    notes: Notes,
}

type Notes = std::rc::Rc<std::cell::RefCell<Vec<String>>>;

/// The card's registers with every write noted, and the reads between them counted:
/// what the firmware's sequencer program does to the card, for the log.
struct Traced<'a> {
    io: Registers<'a>,
    notes: Notes,
    reads: u32,
    last: (u32, u32),
}

impl Traced<'_> {
    /// Notes the reads since the last write, if any.
    fn settle(&mut self) {
        if self.reads > 0 {
            self.notes.borrow_mut().push(format!("seq: {} read(s), the last {:#08x} = {:#010x}", self.reads, self.last.0, self.last.1));
            self.reads = 0;
        }
    }
}

impl Mmio for Traced<'_> {
    fn read32(&mut self, offset: u32) -> u32 {
        let value = self.io.read32(offset);
        self.reads += 1;
        self.last = (offset, value);
        value
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.settle();
        self.notes.borrow_mut().push(format!("seq: write {offset:#08x} = {value:#010x}"));
        self.io.write32(offset, value);
    }
}

impl Session<'_> {
    fn fetch(&mut self) {
        for (i, piece) in self.local.chunks_mut(256 * 1024).enumerate() {
            if let Err(e) = self.card.call(OP_DMA_READ, (self.at + i * 256 * 1024) as u32, 0, &[], piece) {
                self.card.failed.borrow_mut().get_or_insert(e);
            }
        }
        self.fetched.clone_from(&self.local);
    }

    /// Writes back the runs of bytes this side changed, the highest first: a queue's
    /// pointers are at its start and must change after the elements they point past.
    fn flush(&mut self) {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < self.local.len() {
            if self.local[i] == self.fetched[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < self.local.len() && (self.local[i] != self.fetched[i] || (i % 4 != 0)) {
                i += 1;
            }
            runs.push((start, i));
        }
        for (start, end) in runs.into_iter().rev() {
            for (n, piece) in self.local[start..end].chunks(32 * 1024).enumerate() {
                self.card.put(OP_DMA_WRITE, (self.at + start + n * 32 * 1024) as u32, 0, piece);
            }
        }
        self.fetched.clone_from(&self.local);
    }
}

impl sequencer::Host for Session<'_> {
    fn delay_us(&mut self, micros: u32) {
        std::thread::sleep(std::time::Duration::from_micros(micros as u64));
    }
    /// As nouveau's sequencer does it (r535 gsp.c, GSP_SEQ_BUF_OPCODE_CORE_RESET): the reset,
    /// then the two writes that let the processor fetch from system memory by physical
    /// address (0x624 bit 7 set, 0x10c zero). The third run on the real card did the reset
    /// alone: the core then halted with 0xfe in its mailbox and the resume never handed over.
    fn reset_gsp_core(&mut self) -> Result<(), falcon::Error> {
        let mut io = Registers(self.card);
        let done = Falcon::GSP.reset(&mut io, &mut Time(Instant::now()), self.boot0);
        if done.is_ok() {
            let ctl = io.read32(nvidia::GSP + falcon::FBIF_CTL);
            io.write32(nvidia::GSP + falcon::FBIF_CTL, ctl | falcon::FBIF_CTL_ALLOW_PHYS_NO_CTX);
            io.write32(nvidia::GSP + falcon::DMACTL, 0);
            self.notes.borrow_mut().push(format!("core reset: done; FBIF_CTL {ctl:#010x} -> {:#010x}, DMACTL 0", io.read32(nvidia::GSP + falcon::FBIF_CTL)));
        } else {
            self.notes.borrow_mut().push("core reset: FAILED".into());
        }
        done
    }
    fn start_gsp_core(&mut self) {
        Falcon::GSP.start(&mut Registers(self.card));
        self.notes.borrow_mut().push("core start".into());
    }
    fn wait_for_gsp_halt(&mut self) -> bool {
        let halted = Falcon::GSP.wait_halt(&mut Registers(self.card), &mut Time(Instant::now())).is_ok();
        let (m0, m1) = Falcon::GSP.mailboxes(&mut Registers(self.card));
        self.notes.borrow_mut().push(format!("core wait for halt: {}; GSP mailboxes {m0:#010x} {m1:#010x}", if halted { "halted" } else { "NOT halted in time" }));
        halted
    }
    /// As nouveau's sequencer does it (r535 gsp.c, GSP_SEQ_BUF_OPCODE_CORE_RESUME): the GSP
    /// reset into RISC-V mode, the libos arguments' address in its mailboxes again, SEC2
    /// started again (the booter goes on from where it halted), a wait of two seconds at most
    /// for the hand-off bit (register 0x1180f8, bit 26), SEC2's mailbox 0 must read 0, the
    /// application version into the GSP's register 0x080, and the RISC-V core must run.
    /// The code on a failure: 0xE0000001 the reset, 0xE0000002 the hand-off bit never came,
    /// 0xE0000003 the core does not run; anything else is SEC2's mailbox 0.
    fn resume_gsp_core(&mut self) -> Result<(), u32> {
        let (mut io, mut clock) = (Registers(self.card), Time(Instant::now()));
        if let Err(e) = gspcore::reset_to_riscv(&mut io, &mut clock) {
            self.notes.borrow_mut().push(format!("core resume: the GSP reset failed: {e}"));
            return Err(0xE000_0001);
        }
        gspcore::set_libos_address(&mut io, self.libos_address);
        Falcon(nvidia::SEC2).start(&mut io);
        let began = Instant::now();
        let mut handoff = io.read32(0x11_80F8);
        while handoff & 0x0400_0000 == 0 || handoff == 0xFFFF_FFFF {
            if began.elapsed().as_millis() >= 2000 {
                let (m0, m1) = Falcon(nvidia::SEC2).mailboxes(&mut io);
                self.notes.borrow_mut().push(format!("core resume: register 0x1180f8 reads {handoff:#010x} after 2 s: bit 26 never came; SEC2 CPUCTL {:#010x}, mailboxes {m0:#010x} {m1:#010x}", io.read32(nvidia::SEC2 + falcon::CPUCTL)));
                return Err(0xE000_0002);
            }
            handoff = io.read32(0x11_80F8);
        }
        let mailbox0 = io.read32(nvidia::SEC2 + falcon::MAILBOX0);
        self.notes.borrow_mut().push(format!("core resume: hand-off bit after {} ms (0x1180f8 = {handoff:#010x}), SEC2 mailbox 0 = {mailbox0:#010x}", began.elapsed().as_millis()));
        if mailbox0 != 0 {
            return Err(mailbox0);
        }
        io.write32(nvidia::GSP + 0x080, self.app_version);
        if let Err(e) = gspcore::wait_running(&mut io, &mut clock) {
            self.notes.borrow_mut().push(format!("core resume: {e}"));
            return Err(0xE000_0003);
        }
        self.notes.borrow_mut().push("core resume: the RISC-V core runs again".into());
        Ok(())
    }
}

impl bootloop::Host for Session<'_> {
    fn shared(&mut self) -> &mut [u8] {
        self.flush();
        self.fetch();
        &mut self.local
    }
    fn doorbell(&mut self) {
        self.flush();
        gspcore::ring_doorbell(&mut Registers(self.card));
    }
    fn micros(&mut self) -> u64 {
        self.began.elapsed().as_micros() as u64
    }
}

/// Requests to the running firmware, one at a time: each is sent and its answer waited
/// for (5 s at most); what else the firmware says meanwhile goes into `heard`.
struct Line<'a, 'b> {
    card: &'a Card,
    conversation: &'b mut bootloop::Boot,
    session: &'b mut Session<'a>,
    heard: Vec<String>,
}

impl rmsession::Transport for Line<'_, '_> {
    fn call(&mut self, function: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        let began = Instant::now();
        let answer = self.conversation.call(&mut Registers(self.card), self.session, function, params, 5_000_000);
        self.session.flush();
        self.card.check()?;
        let (reply, events) = answer.map_err(|e| e.to_string())?;
        self.heard.extend(events.iter().map(|e| format!("meanwhile: {e:?}")));
        self.heard.push(format!("{} answered in {} ms", rpc::function_name(function), began.elapsed().as_millis()));
        Ok(reply)
    }
}

/// Writes VO's changed page tables to the card: a table VO has not written before goes
/// whole; of one it has, only the words VO changed since. The firmware writes entries of
/// its own into the same tables (for the part of the address space it manages), and a
/// whole table written again from VO's copy would wipe those out. That is what stopped
/// the first copy job: the card took the commands and faulted in the copy engine.
fn put_tables(window: &mut vram::Window, io: &mut Registers, written: &mut std::collections::BTreeMap<u64, Vec<u8>>, changes: Vec<(u64, Vec<u8>)>) -> R<Vec<String>> {
    let mut said = Vec::new();
    for (at, bytes) in changes {
        match written.get(&at).filter(|old| old.len() == bytes.len()) {
            Some(old) => {
                let mut words = 0;
                for (k, (new, was)) in bytes.chunks(4).zip(old.chunks(4)).enumerate() {
                    if new != was {
                        window.write32(io, at + 4 * k as u64, u32::from_le_bytes(new.try_into().unwrap())).map_err(|e| e.to_string())?;
                        words += 1;
                    }
                }
                said.push(format!("table at {at:#x}: {words} changed word(s) written"));
            }
            None => {
                window.write(io, at, &bytes).map_err(|e| e.to_string())?;
                said.push(format!("table at {at:#x}: {} bytes written (new)", bytes.len()));
            }
        }
        written.insert(at, bytes);
    }
    Ok(said)
}

/// Listens to the firmware for `millis` and writes what it says to the log: an error it
/// logs in full, a stopped channel with its fields named (rpc_rc_triggered: engine type,
/// channel, exception type, scope, partition attribute), anything else with its first bytes.
fn listen(line: &mut Line, log: &mut Log, millis: u64) -> Vec<bootloop::Event> {
    let began = Instant::now();
    let mut heard = Vec::new();
    loop {
        match line.conversation.step(&mut Registers(line.card), line.session) {
            Ok(Some(event)) => {
                match &event {
                    bootloop::Event::OsErrorLog(text) => log.say(&format!("  the firmware's error log: {text}")),
                    bootloop::Event::Other { function, head, .. } if *function == rpc::RC_TRIGGERED && head.len() >= 16 => {
                        let w = |k: usize| u32::from_le_bytes(head[4 * k..4 * k + 4].try_into().unwrap());
                        log.say(&format!("  the firmware stopped a channel (RC_TRIGGERED): engine type {} ({}), channel {}, exception type {} (the Xid number), scope {}", w(0), fifoinfo::engine_type_name(w(0)), w(1), w(2), w(3)));
                    }
                    bootloop::Event::Other { function, name, bytes, head } => log.say(&format!("  the firmware says: {name} (function {function}), {bytes} bytes: {head:02x?}")),
                    other => log.say(&format!("  the firmware says: {other:?}")),
                }
                heard.push(event);
            }
            Ok(None) => {
                if began.elapsed().as_millis() as u64 >= millis {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(e) => {
                log.say(&format!("  reading the firmware's messages failed: {e}"));
                break;
            }
        }
    }
    line.session.flush();
    heard
}

/// Reads VO's page tables back from the card and lists every entry that is not what VO
/// wrote: those are the firmware's own writes into VO's tables (or damage).
fn foreign_entries(window: &mut vram::Window, io: &mut Registers, written: &std::collections::BTreeMap<u64, Vec<u8>>) -> Vec<String> {
    let mut found = Vec::new();
    for (at, ours) in written {
        match window.read(io, *at, ours.len()) {
            Ok(theirs) => {
                for (k, (card, vo)) in theirs.chunks(8).zip(ours.chunks(8)).enumerate() {
                    if card != vo && card.len() == 8 {
                        found.push(format!("table {at:#x}, entry {k}: the card holds {:#018x}, VO wrote {:#018x}", u64::from_le_bytes(card.try_into().unwrap()), u64::from_le_bytes(vo.try_into().unwrap())));
                    }
                }
            }
            Err(e) => found.push(format!("table {at:#x} could not be read back: {e}")),
        }
    }
    found
}

/// The card's record of its last MMU fault, from the registers the Linux nouveau driver
/// reads it from on this generation (nvkm/subdev/fault/tu102.c, the fields as in
/// gv100.c): only read here. Under GSP-RM the firmware may have taken the record already.
fn fault_record(io: &mut Registers) -> Vec<String> {
    let (lo, hi, info0, inst_hi, info1, status) = (io.read32(0xB8_3080), io.read32(0xB8_3084), io.read32(0xB8_3088), io.read32(0xB8_308C), io.read32(0xB8_3090), io.read32(0xB8_3094));
    let reason = match info1 & 0x1F {
        0 => "no page directory entry (PDE)",
        1 => "wrong page directory size",
        2 => "no page table entry (PTE)",
        3 => "address above the limit",
        4 => "instance block not bound",
        5 => "privilege violation",
        6 => "write to a read-only page",
        8 => "pitch mask violation",
        9 => "work creation",
        10 => "unsupported aperture",
        11 => "compression failure",
        12 => "unsupported kind",
        13 => "region violation",
        14 => "poisoned",
        15 => "atomic violation",
        _ => "a reason VO has no name for",
    };
    let access = match (info1 >> 16) & 0xF {
        0 => "a read",
        1 => "a write",
        2 => "an atomic access",
        3 => "a prefetch",
        _ => "an access VO has no name for",
    };
    vec![
        format!("registers 0xb83080.. read: address {hi:#010x} {lo:#010x}, info0 {info0:#010x}, instance high {inst_hi:#010x}, info1 {info1:#010x}, status {status:#010x}"),
        format!("as nouveau reads them: {} at address {:#x} by engine id {} (client {}, {}), instance block {:#x}; reason {}: {reason}; the record is {}", access, (hi as u64) << 32 | lo as u64, info0 & 0xFF, (info1 >> 8) & 0x7F, if info1 & 0x0010_0000 != 0 { "hub" } else { "gpc" }, (inst_hi as u64) << 32 | (info0 & 0xFFFF_F000) as u64, info1 & 0x1F, if info1 & 0x8000_0000 != 0 { "marked valid" } else { "NOT marked valid (the values may be stale or already taken by the firmware)" }),
    ]
}

/// Flushes the card's cache of address translations for one page directory, as nouveau
/// does after every mapping on this generation (tu102_vmm_flush): the directory's address
/// into 0xb830a0 (shifted down by 8) and 0xb830a4, then 0xb830b0 = bit 31 with "all pages",
/// and a wait of two seconds at most for bit 31 to clear. Returns the reads it took and
/// whether the card was still busy at the end.
fn flush_translations(io: &mut Registers, page_directory: u64) -> (u32, bool) {
    io.write32(0xB8_30A0, (page_directory >> 8) as u32);
    io.write32(0xB8_30A4, 0);
    io.write32(0xB8_30B0, 0x8000_0001);
    let began = Instant::now();
    let mut reads = 0;
    loop {
        reads += 1;
        let busy = io.read32(0xB8_30B0) & 0x8000_0000 != 0;
        if !busy || began.elapsed().as_millis() >= 2000 {
            return (reads, busy);
        }
    }
}

/// A 64-bit BAR's address from two configuration registers.
fn bar64(card: &Card, at: u32) -> u64 {
    (card.config_read(at + 4) as u64) << 32 | (card.config_read(at) & !0xF) as u64
}

/// Starts NVIDIA's GSP firmware on the card. Err names the step that failed.
fn boot(card: &Card, log: &mut Log, experiment: bool) -> R<()> {
    let i = card.info;
    let mut io = Registers(card);
    let mut clock = Time(Instant::now());
    let mut step = 0;
    let mut begin = |log: &mut Log, what: &str| {
        step += 1;
        log.say(&format!("step {step}: {what}"));
        step
    };

    let n = begin(log, "the firmware files");
    let dir = std::path::Path::new("firmware").join("nvidia").join("ad104").join("gsp");
    let file = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("step {n}: {}: {e}", dir.join(name).display()));
    let (gsp, bootloader, booter_load) = (file("gsp-535.113.01.bin")?, file("bootloader-535.113.01.bin")?, file("booter_load-535.113.01.bin")?);
    log.say(&format!("  gsp {} bytes, bootloader {} bytes, booter_load {} bytes", gsp.len(), bootloader.len(), booter_load.len()));
    let files = bootmem::Files { gsp: &gsp, bootloader: &bootloader };

    let n = begin(log, "the card and its memory layout (reads only)");
    let boot0 = io.read32(nvidia::BOOT_0 as u32);
    if !falcon::chip_is_known(boot0) {
        return Err(format!("step {n}: BOOT_0 reads {boot0:#010x}, which is not the chip this was written for"));
    }
    // What differs between GPU generations is asked of one table (vi0_arch::gpu); a chip
    // of a generation VO has no module for is refused here, before anything is written.
    let Some(generation) = vi0_arch::gpu::of(boot0) else {
        return Err(format!("step {n}: BOOT_0 reads {boot0:#010x}: VO has no module for this chip's generation yet"));
    };
    log.say(&format!("  generation: {} (firmware {}, launch descriptor {:?}, instructions {:?}; classes: channel {:#06x}, copy {:#06x}, 3D {:#06x}, compute {:#06x})", generation.name, generation.firmware.version, generation.qmd, generation.instructions, generation.classes.channel, generation.classes.copy, generation.classes.threed, generation.classes.compute));
    let layout = falcon::read_fb_layout(&mut io).map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  BOOT_0 {boot0:#010x}; VRAM {:#x} bytes; FRTS {:#x}..{:#x}; VGA workspace {:#x}..{:#x}", layout.vram, layout.frts.start, layout.frts.end, layout.vga_workspace.start, layout.vga_workspace.end));
    card.check().map_err(|e| format!("step {n}: {e}"))?;

    let n = begin(log, "PCI command register: memory, bus master, interrupt line off");
    let command = card.config_read(0x04);
    card.config_write(0x04, command & 0xFFFF | 0x406);
    log.say(&format!("  {:#06x} -> {:#06x}", command & 0xFFFF, card.config_read(0x04) & 0xFFFF));
    card.check().map_err(|e| format!("step {n}: {e}"))?;

    let n = begin(log, "FWSEC (the protected region at the top of VRAM)");
    let mut wpr2 = falcon::Wpr2::read(&mut io);
    if wpr2.is_set() {
        log.say(&format!("  already there since power-on: WPR2 lo {:#010x} hi {:#010x}; FWSEC is not run again", wpr2.lo, wpr2.hi));
    } else {
        let rom = nvidia::read_rom(&mut io);
        log.say(&format!("  WPR2 not set: running FWSEC from the card's ROM ({} bytes read; nothing is written to the ROM)", rom.bytes.len()));
        let done = falcon::run_fwsec_frts(&mut io, &mut clock, &mut Memory(card), &rom.bytes).map_err(|e| format!("step {n}: {e}"))?;
        log.say(&format!("  FWSEC succeeded: {} code and {} data blocks, mailboxes {:#010x} {:#010x}, FRTS status {:#010x}", done.code_blocks, done.data_blocks, done.mailbox0, done.mailbox1, done.frts_status));
        wpr2 = done.wpr2;
    }
    if wpr2.start() != layout.frts.start {
        return Err(format!("step {n}: the protected region starts at {:#x}, but the layout VO computes puts FRTS at {:#x}", wpr2.start(), layout.frts.start));
    }
    card.check().map_err(|e| format!("step {n}: {e}"))?;

    let n = begin(log, "the booter file and its signature (reads the SEC2 fuse)");
    let prepared = booter::prepare(&mut io, &booter_load).map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  fuse register {:#x} reads {:#x}: signature {} is used; engine id {}, microcode id {}", prepared.fuse_register, prepared.fuse, prepared.signature, prepared.engine_id, prepared.ucode_id));

    let n = begin(log, "the firmware into the memory the card reads");
    let needed = bootmem::needed(&files).map_err(|e| format!("step {n}: {e}"))?;
    let booter_at = needed.div_ceil(4096) * 4096;
    let total = booter_at + booter::bytes_needed(&prepared);
    log.say(&format!("  {needed} bytes for the firmware and its tables, the booter at offset {booter_at:#x}; {total} bytes in all, the driver holds {} at {:#x}", i.dma_len, i.dma_physical));
    if total as u64 > i.dma_len {
        return Err(format!("step {n}: {total} bytes are needed, and VO's driver holds {} (it takes its memory when it loads: load the newer driver, or restart Windows so that a larger piece is free)", i.dma_len));
    }
    let vga = (layout.vga_workspace.start, layout.vga_workspace.end - layout.vga_workspace.start);
    let placed = bootmem::place(&mut Memory(card), &files, layout.vram, Some(vga)).map_err(|e| format!("step {n}: {e}"))?;
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  placed: image {:?}, radix3 {:?} {:?} {:?}, signature {:?}, bootloader {:?}", placed.image, placed.radix3_level0, placed.radix3_level1, placed.radix3_level2, placed.signature, placed.bootloader));
    log.say(&format!("  placed: WPR meta {:?} at {:#x}, libos {:?} at {:#x}, RM args {:?}, logs {:?} {:?} {:?}, shared block at {:#x} ({} bytes)", placed.wpr_meta, placed.wpr_meta_address, placed.libos, placed.libos_address, placed.rmargs, placed.loginit, placed.logintr, placed.logrm, placed.shared_offset, placed.shared.total_bytes));
    let l = &placed.layout;
    log.say(&format!("  top of VRAM: non-WPR heap {:#x?}, WPR {:#x?}, heap {:#x?}, image {:#x?}, bootloader {:#x?}, FRTS {:#x?}", l.non_wpr_heap, l.wpr, l.heap, l.elf, l.boot, l.frts));
    if l.frts.0 != layout.frts.start {
        return Err(format!("step {n}: the two layouts disagree on FRTS: {:#x} here, {:#x} where FWSEC put it", l.frts.0, layout.frts.start));
    }

    let n = begin(log, "the GSP processor: reset into RISC-V mode, the libos arguments' address in its mailboxes");
    gspcore::reset_to_riscv(&mut io, &mut clock).map_err(|e| format!("step {n}: {e}"))?;
    gspcore::set_libos_address(&mut io, placed.libos_address);
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    for line in gspcore::describe(&mut io) {
        log.say(&format!("  {line}"));
    }

    let n = begin(log, "the two first commands into the command queue (system info, registry)");
    let machine = sysinfo::Machine {
        bar0: i.bar0_physical,
        bar0_len: 16 << 20,
        bar1: bar64(card, 0x14),
        bar1_len: 0,
        bar3: bar64(card, 0x1C),
        bar3_len: 0,
        vendor: nvidia::VENDOR,
        device: i.device_id as u16,
        sub_vendor: card.config_read(0x2C) as u16,
        sub_device: (card.config_read(0x2C) >> 16) as u16,
        revision: card.config_read(0x08) as u8,
        bus: i.bus as u8,
        slot: i.device as u8,
        function: i.function as u8,
    };
    log.say(&format!("  BAR1 {:#x}, BAR3 {:#x}, subsystem {:04x}:{:04x}, revision {:02x}", machine.bar1, machine.bar3, machine.sub_vendor, machine.sub_device, machine.revision));
    let len = placed.shared.total_bytes as usize;
    let app_version = vi0_arch::gspfw::bootloader(&bootloader).map_err(|e| format!("step {n}: {e}"))?.desc.app_version;
    let mut session = Session { card, at: placed.shared_offset, local: vec![0; len], fetched: vec![0; len], began: Instant::now(), boot0, libos_address: placed.libos_address, app_version, notes: Notes::default() };
    let mut conversation = bootloop::Boot::new(&placed.shared);
    let info = sysinfo::system_info(&machine);
    let registry = sysinfo::registry(sysinfo::DEFAULT_REGISTRY);
    for (name, function, params) in [("GSP_SET_SYSTEM_INFO", rpc::GSP_SET_SYSTEM_INFO, &info), ("SET_REGISTRY", rpc::SET_REGISTRY, &registry)] {
        let sequence = conversation.send(&mut session, function, params).map_err(|e| format!("step {n}: {name}: {e}"))?;
        session.flush();
        log.say(&format!("  {name}: {} bytes queued, sequence {sequence}", params.len()));
    }
    card.check().map_err(|e| format!("step {n}: {e}"))?;

    let n = begin(log, "the booter on SEC2 (it loads the firmware into the protected region and starts it)");
    let done = booter::run(&mut io, &mut clock, &mut Memory(card), booter_at, &prepared, placed.wpr_meta_address).map_err(|e| format!("step {n}: {e}"))?;
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  the booter ran and halted: {} code and {} data blocks, mailboxes {:#010x} {:#010x}", done.code_blocks, done.data_blocks, done.mailbox0, done.mailbox1));

    let n = begin(log, "is the firmware's RISC-V core running");
    let running = gspcore::wait_running(&mut io, &mut clock);
    for line in gspcore::describe(&mut io) {
        log.say(&format!("  {line}"));
    }
    running.map_err(|e| format!("step {n}: {e}"))?;
    log.say("  THE FIRMWARE'S CORE IS RUNNING.");

    let n = begin(log, "the conversation, until the firmware says GSP_INIT_DONE (15 s at most)");
    let began = Instant::now();
    loop {
        let mut traced = Traced { io: Registers(card), notes: session.notes.clone(), reads: 0, last: (0, 0) };
        let event = conversation.step(&mut traced, &mut session);
        traced.settle();
        session.flush();
        for note in session.notes.borrow_mut().drain(..) {
            log.say(&format!("  {note}"));
        }
        card.check().map_err(|e| format!("step {n}: {e}"))?;
        match event {
            Ok(Some(bootloop::Event::InitDone)) => {
                log.say(&format!("  GSP_INIT_DONE after {} ms", began.elapsed().as_millis()));
                break;
            }
            Ok(Some(event)) => log.say(&format!("  {} ms: {event:?}", began.elapsed().as_millis())),
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(1)),
            Err(e) => return Err(format!("step {n}: after {} ms: {e}", began.elapsed().as_millis())),
        }
        if began.elapsed().as_secs() >= 15 {
            let p = conversation.pointers(bootloop::Host::shared(&mut session));
            return Err(format!("step {n}: no GSP_INIT_DONE in 15 s; queue pointers: command write {} read {}, status write {} read {}", p.cmd_write, p.cmd_read, p.stat_write, p.stat_read));
        }
    }
    log.say("GSP-RM IS UP: the firmware answered and says it is ready.");

    let n = begin(log, "the first requests: what the card is, then a client, a device and a subdevice in the firmware");
    let client = rmobjects::client_handle(0);
    let (device, subdevice) = (rmobjects::device_handle(client), rmobjects::subdevice_handle(client));
    let requests = rmsession::Requests {
        static_info: staticinfo::request(),
        client: rmalloc::alloc(client, client, client, rmobjects::NV01_ROOT, &rmobjects::client_params(client)),
        device: rmalloc::alloc(client, client, device, rmobjects::NV01_DEVICE_0, &rmobjects::device_params(client)),
        subdevice: rmalloc::alloc(client, device, subdevice, rmobjects::NV20_SUBDEVICE_0, &rmobjects::subdevice_params()),
    };
    log.say(&format!("  handles: client {client:#010x}, device {device:#010x}, subdevice {subdevice:#010x}"));
    let mut line = Line { card, conversation: &mut conversation, session: &mut session, heard: Vec::new() };
    let mut said: Vec<String> = Vec::new();
    let replies = rmsession::run(&mut line, &requests, &mut |text: &str| said.push(text.to_string()));
    for text in said.iter().chain(&line.heard) {
        log.say(&format!("  {text}"));
    }
    let replies = replies.map_err(|e| format!("step {n}: {e}"))?;
    let info = staticinfo::parse(&replies.static_info).map_err(|e| format!("step {n}: the static info: {e}"))?;
    for text in staticinfo::describe(&info) {
        log.say(&format!("  {text}"));
    }
    for (name, reply) in [("client", &replies.client), ("device", &replies.device), ("subdevice", &replies.subdevice)] {
        let made = rmalloc::alloc_reply(reply).map_err(|e| format!("step {n}: the {name}: {e}"))?;
        log.say(&format!("  the {name} is made: object {:#010x}, status {:#x} ({}), {} bytes of parameters back", made.object, made.status, rmalloc::status_name(made.status), made.params.len()));
    }
    log.say("THE FIRMWARE ANSWERS REQUESTS: it described the card and made the three objects.");
    for text in line.heard.drain(..) {
        log.say(&format!("  {text}"));
    }

    let n = begin(log, "the card's own memory: a first write and read back, through the window in its registers");
    // The largest region the firmware gives a driver for its own use; VO hands it out from its start.
    let Some(heap) = info.fb_regions.iter().filter(|r| r.compressible && r.iso && !r.protected).max_by_key(|r| r.limit.saturating_sub(r.base)) else {
        return Err(format!("step {n}: the firmware named no memory region a driver may use"));
    };
    let mut next = heap.base.div_ceil(0x1_0000) * 0x1_0000;
    let heap_end = heap.limit;
    log.say(&format!("  VO's memory on the card: {:#x} to {:#x}; handing out from {next:#x}", heap.base, heap.limit));
    let mut take = |bytes: usize| -> Option<u64> {
        let at = next;
        let end = at.checked_add((bytes as u64).div_ceil(4096) * 4096)?;
        (end <= heap_end).then(|| {
            next = end;
            at
        })
    };
    let mut window = vram::Window::new();
    let Some(scratch) = take(4096) else { return Err(format!("step {n}: no room in VO's memory on the card")) };
    let pattern: Vec<u8> = (0..64u32).flat_map(|i| (0x5660_0000 | i * 0x0101).to_le_bytes()).collect();
    let before = window.read(&mut io, scratch, pattern.len()).map_err(|e| format!("step {n}: {e}"))?;
    window.write(&mut io, scratch, &pattern).map_err(|e| format!("step {n}: {e}"))?;
    let after = window.read(&mut io, scratch, pattern.len()).map_err(|e| format!("step {n}: {e}"))?;
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  at {scratch:#x}: before the write the first word read {:#010x}; after it {:#010x} (written {:#010x})", u32::from_le_bytes(before[..4].try_into().unwrap()), u32::from_le_bytes(after[..4].try_into().unwrap()), u32::from_le_bytes(pattern[..4].try_into().unwrap())));
    if after != pattern {
        let wrong = after.iter().zip(&pattern).filter(|(a, b)| a != b).count();
        return Err(format!("step {n}: what was read back differs from what was written in {wrong} of {} bytes: the window does not reach the card's memory as expected", pattern.len()));
    }
    log.say("  the card's memory keeps what VO writes.");

    let n = begin(log, "page tables of our own on the card, for the part of the address space the firmware manages");
    let start = vaspace::SPLIT_VAS_SERVER_RM_MANAGED_VA_START;
    let mut tables = gmmu::Tables::new(&mut take).map_err(|e| format!("step {n}: {e}"))?;
    let levels = tables.reserve(&mut take, start, 29).map_err(|e| format!("step {n}: {e}"))?;
    let mut written: std::collections::BTreeMap<u64, Vec<u8>> = std::collections::BTreeMap::new();
    for (at, bytes) in tables.writes() {
        window.write(&mut io, at, &bytes).map_err(|e| format!("step {n}: {e}"))?;
        let back = window.read(&mut io, at, bytes.len()).map_err(|e| format!("step {n}: {e}"))?;
        if back != bytes {
            return Err(format!("step {n}: the table at {at:#x} ({} bytes) does not read back as written", bytes.len()));
        }
        log.say(&format!("  table at {at:#x}: {} bytes written and read back", bytes.len()));
        written.insert(at, bytes);
    }
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    let levels: Vec<vaspace::Level> = levels.iter().map(|&(phys_address, size, shift)| vaspace::Level { phys_address, size, aperture: 1, page_shift: shift as u8 }).collect();
    for (i, l) in levels.iter().enumerate() {
        log.say(&format!("  level {i}: table at {:#x}, {} bytes, page shift {}", l.phys_address, l.size, l.page_shift));
    }

    let n = begin(log, "an address space of our own in the firmware (its own client and device, FERMI_VASPACE_A, our tables handed over)");
    let own = rmobjects::client_handle(1);
    let (own_device, space) = (rmobjects::device_handle(own), vaspace::handle());
    // An address space a channel runs in is made "externally owned", and the firmware is
    // told its page directory with NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY on the device:
    // that is the path nouveau takes for every channel's address space
    // (r535_mmu_promote_vmm -> r535_mmu_vaspace_new(external = true)). VO first took the
    // other path of that function (the PDE copy): the firmware accepted it, never wrote an
    // entry into VO's tables, and the copy engine faulted on its first job.
    // NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS, 32 bytes: physAddress u64 @0, numEntries
    // u32 @8, flags u32 @12 (aperture VIDMEM = 0), hVASpace u32 @16, chId, subDeviceId and
    // pasid zero as nouveau leaves them.
    let mut directory = vec![0u8; 32];
    directory[0..8].copy_from_slice(&tables.root.to_le_bytes());
    directory[8..12].copy_from_slice(&(1u32 << gmmu::LEVELS[0].bits).to_le_bytes());
    directory[16..20].copy_from_slice(&space.to_le_bytes());
    log.say(&format!("  the address space is externally owned; SET_PAGE_DIRECTORY (sent as the fourth request, in the place of the PDE copy): page directory {:#x}, {} entries, in the card's memory", tables.root, 1u32 << gmmu::LEVELS[0].bits));
    let _ = &levels;
    let requests = vmsession::Requests {
        client: rmalloc::alloc(own, own, own, rmobjects::NV01_ROOT, &rmobjects::client_params(own)),
        device: rmalloc::alloc(own, own, own_device, rmobjects::NV01_DEVICE_0, &rmobjects::device_params(own)),
        vaspace: rmalloc::alloc(own, own_device, space, vaspace::FERMI_VASPACE_A, &vaspace::alloc_params(true)),
        copy_pdes: rmctrl::control(own, own_device, vaspace::NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &directory),
    };
    log.say(&format!("  handles: client {own:#010x}, device {own_device:#010x}, address space {space:#010x}"));
    let mut said: Vec<String> = Vec::new();
    let made = vmsession::run(&mut line, &requests, &mut |text: &str| said.push(text.to_string()));
    for text in said.iter().chain(&line.heard) {
        log.say(&format!("  {text}"));
    }
    made.map_err(|e| format!("step {n}: {e}"))?;
    log.say("VO HAS AN ADDRESS SPACE IN THE FIRMWARE, with page tables it wrote into the card's memory itself.");
    // The firmware's own entry in VO's table, for the part of the address space it manages:
    // it must be there now, and still be there after VO maps pages of its own.
    let managed = levels.last().map(|l| l.phys_address + 8 * ((start >> 29) & 0x1FF)).unwrap_or(0);
    let firmware_entry = |window: &mut vram::Window, io: &mut Registers| -> R<u64> {
        let b = window.read(io, managed, 8).map_err(|e| e.to_string())?;
        Ok(u64::from_le_bytes(b[..8].try_into().unwrap()))
    };
    let entry_then = firmware_entry(&mut window, &mut io).map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  the firmware's entry in VO's table at {managed:#x}: {entry_then:#018x}{}", if entry_then == 0 { " (empty: the firmware has written nothing there)" } else { "" }));
    let foreign = foreign_entries(&mut window, &mut io, &written);
    log.say(&format!("  entries in VO's tables that VO did not write, right after the firmware was given them: {}", foreign.len()));
    for text in foreign.iter().take(40) {
        log.say(&format!("    {text}"));
    }
    for text in fault_record(&mut io) {
        log.say(&format!("  the card's fault record before any job: {text}"));
    }
    for text in line.heard.drain(..) {
        log.say(&format!("  {text}"));
    }

    let n = begin(log, "the card's engines and run lists, and the size of a channel's method buffer (asked of the firmware's own subdevice)");
    use rmsession::Transport as _;
    let (inner_client, inner_subdevice) = (info.internal_client, info.internal_subdevice);
    let mut engines: Vec<fifoinfo::Engine> = Vec::new();
    let mut index = 0;
    loop {
        let request = rmctrl::control(inner_client, inner_subdevice, fifoinfo::GET_DEVICE_INFO_TABLE, &fifoinfo::table_request(index));
        let reply = line.call(rpc::GSP_RM_CONTROL, &request).map_err(|e| format!("step {n}: the device info table from index {index}: {e}"))?;
        let reply = rmctrl::control_reply(&reply).map_err(|e| format!("step {n}: the device info table from index {index}: {e}"))?;
        let table = fifoinfo::table_reply(reply.params).map_err(|e| format!("step {n}: {e}"))?;
        let got = table.engines.len();
        engines.extend(table.engines);
        if !table.more || got == 0 || engines.len() > 256 {
            break;
        }
        index = table.next_index;
    }
    for text in fifoinfo::describe(&engines) {
        log.say(&format!("  {text}"));
    }
    let request = rmctrl::control(inner_client, inner_subdevice, fifoinfo::GET_FAULT_METHOD_BUFFER_SIZE, &fifoinfo::method_buffer_request());
    let reply = line.call(rpc::GSP_RM_CONTROL, &request).map_err(|e| format!("step {n}: the method buffer size: {e}"))?;
    let reply = rmctrl::control_reply(&reply).map_err(|e| format!("step {n}: the method buffer size: {e}"))?;
    let method_bytes = fifoinfo::method_buffer_reply(reply.params).map_err(|e| format!("step {n}: {e}"))? as u64;
    log.say(&format!("  a channel's method buffer: {method_bytes} bytes"));
    line.heard.clear();
    // A copy engine on a run list of its own. The copy engines that share the graphics
    // engine's run list work for graphics: Linux leaves them out when it picks one for
    // copies (nvif_fifo_runlist_ce, used by nouveau_accel_ce_init). VO's first copy job ran
    // on COPY0 of run list 0, GR0's run list, and the firmware stopped the channel with an
    // MMU fault that it reported against GR0.
    let name = |e: &fifoinfo::Engine| fifoinfo::engine_type_name(e.engine_type);
    let Some(engine) = engines.iter().find(|e| name(e).starts_with("COPY") && !engines.iter().any(|g| g.runlist == e.runlist && name(g).starts_with("GR"))) else {
        return Err(format!("step {n}: the firmware named no copy engine on a run list of its own ({} entries)", engines.len()));
    };
    log.say(&format!("  the channel goes to {} (engine type {}, run list {})", fifoinfo::engine_type_name(engine.engine_type), engine.engine_type, engine.runlist));

    let n = begin(log, "the channel's memory on the card: instance block, USERD, a GPFIFO and a pushbuffer, the last two mapped in VO's address space");
    let chid = 0u32;
    let mut page = |what: &str| -> R<u64> {
        let at = take(4096).ok_or(format!("no room in VO's memory on the card for {what}"))?;
        window.write(&mut io, at, &[0u8; 4096]).map_err(|e| format!("{what}: {e}"))?;
        Ok(at)
    };
    let (instance, userd_page, gpfifo, pushbuffer) = (
        page("the instance block").map_err(|e| format!("step {n}: {e}"))?,
        page("the USERD page").map_err(|e| format!("step {n}: {e}"))?,
        page("the GPFIFO").map_err(|e| format!("step {n}: {e}"))?,
        page("the pushbuffer").map_err(|e| format!("step {n}: {e}"))?,
    );
    let userd = chanmem::userd_address(userd_page, chid);
    let (gpfifo_va, pushbuffer_va) = (0x0010_0000u64, 0x0010_1000u64);
    tables.map(&mut take, gpfifo_va, gpfifo, 1, false).map_err(|e| format!("step {n}: mapping the GPFIFO: {e}"))?;
    tables.map(&mut take, pushbuffer_va, pushbuffer, 1, false).map_err(|e| format!("step {n}: mapping the pushbuffer: {e}"))?;
    for text in put_tables(&mut window, &mut io, &mut written, tables.writes()).map_err(|e| format!("step {n}: {e}"))? {
        log.say(&format!("  {text}"));
    }
    let (reads, still_busy) = flush_translations(&mut io, tables.root);
    log.say(&format!("  translation cache flushed for the page directory {:#x}, done after {reads} read(s){}", tables.root, if still_busy { " (STILL BUSY after 2 s)" } else { "" }));
    for (offset, word) in chanmem::join(tables.root, 1 << 47) {
        window.write32(&mut io, instance + offset, word).map_err(|e| format!("step {n}: {e}"))?;
        log.say(&format!("  instance block + {offset:#x} = {word:#010x}"));
    }
    // The method buffer is in system memory: a piece of the driver's memory after the booter.
    let method_at = (booter_at + booter::bytes_needed(&prepared)).div_ceil(4096) * 4096;
    if (method_at as u64 + method_bytes) > i.dma_len {
        return Err(format!("step {n}: no room in the driver's memory for a method buffer of {method_bytes} bytes at offset {method_at:#x}"));
    }
    Memory(card).write(method_at, &vec![0u8; method_bytes as usize]);
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  instance block {instance:#x}, USERD {userd:#x}, GPFIFO {gpfifo:#x} at address {gpfifo_va:#x}, pushbuffer {pushbuffer:#x} at address {pushbuffer_va:#x}, method buffer at {:#x} in system memory", i.dma_physical + method_at as u64));

    let n = begin(log, "a channel of our own in the firmware: made, bound to its engine, let run");
    let channel = chanalloc::Channel {
        chid,
        engine_type: engine.engine_type,
        runq: 0,
        privileged: true,
        vaspace: space,
        gpfifo_va,
        gpfifo_bytes: 4096,
        instance,
        instance_bytes: chanmem::INSTANCE_BYTES,
        userd,
        userd_bytes: chanmem::USERD_BYTES,
        method_buffer: i.dma_physical + method_at as u64,
        method_buffer_bytes: method_bytes,
    };
    let handle = chanalloc::handle(chid);
    let requests = chansession::Requests {
        channel: rmalloc::alloc(own, own_device, handle, chanalloc::AMPERE_CHANNEL_GPFIFO_A, &chanalloc::alloc_params(&channel)),
        bind: rmctrl::control(own, handle, chanalloc::NVA06F_CTRL_CMD_BIND, &chanalloc::bind_params(engine.engine_type)),
        schedule: rmctrl::control(own, handle, chanalloc::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &chanalloc::schedule_params(true)),
    };
    log.say(&format!("  handle {handle:#010x}, flags {:#010x}, internal flags {:#010x}", chanalloc::flags(&channel), chanalloc::internal_flags(true)));
    let mut said: Vec<String> = Vec::new();
    let made = chansession::run(&mut line, &requests, &mut |text: &str| said.push(text.to_string()));
    for text in said.iter().chain(&line.heard) {
        log.say(&format!("  {text}"));
    }
    made.map_err(|e| format!("step {n}: {e}"))?;
    line.heard.clear();
    log.say("VO HAS A CHANNEL IN THE FIRMWARE.");

    let n = begin(log, "a first job on the channel: one empty command, the put pointer, the doorbell, and the card's get pointer");
    let entry = chanmem::gpfifo_entry(pushbuffer_va, 1).ok_or(format!("step {n}: the pushbuffer's address does not fit a GPFIFO entry"))?;
    window.write(&mut io, gpfifo, &entry).map_err(|e| format!("step {n}: {e}"))?;
    let get_before = window.read32(&mut io, userd + chanmem::USERD_GP_GET).map_err(|e| format!("step {n}: {e}"))?;
    window.write32(&mut io, userd + chanmem::USERD_GP_PUT, 1).map_err(|e| format!("step {n}: {e}"))?;
    chansubmit::ring_on(&mut io, engine.runlist, chid);
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  GPFIFO entry {:02x?}; GP_GET was {get_before}; GP_PUT = 1; doorbell {:#x} = {:#010x}", entry, chansubmit::DOORBELL, chansubmit::doorbell_handle_on(engine.runlist, chid)));
    let began = Instant::now();
    let took = chansubmit::wait_consumed(
        &mut || window.read32(&mut Registers(card), userd + chanmem::USERD_GP_GET).map_err(|e| e.to_string()),
        &mut || began.elapsed().as_micros() as u64,
        1,
        2_000_000,
    );
    // Whatever the firmware said meanwhile (a fault it reports, for one) belongs in the log.
    let _ = listen(&mut line, log, 300);
    let took = took.map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  the card took the job: GP_GET reached 1 after {took} microseconds"));
    log.say("THE CARD RAN A JOB FROM VO'S CHANNEL, fetched through VO's own page tables.");

    let n = begin(log, "a job that does work: the copy engine copies one page of the card's memory to another (an experiment in two parts)");
    // After a mapping the card's translation cache is flushed, as nouveau does
    // (tu102_vmm_flush). Run 13 on the real card was the experiment that showed it is
    // needed: with the flush the copy ran, and a second copy on fresh pages mapped without
    // it faulted (logs/hw/boot-run13.txt). VO had never flushed, and every copy job before
    // had faulted on pages mapped after the channel had run. Pass `--without-flush` to see
    // that second part again: its fault stops the channel, so it comes last.
    let mut verdict = String::from("the copy ran, with the translation cache flushed after the mapping");
    let parts: &[(&str, bool)] = if experiment { &[("part A, with the translation cache flushed after the mapping", true), ("part B, without the flush", false)] } else { &[("the copy", true)] };
    for (k, &(case, flush)) in parts.iter().enumerate() {
    log.say(&format!("  -- {case} --"));
    let at = 0x10 + 0x80 * k as u64;
    let put = 2 + k as u32;
    let (Some(source), Some(destination)) = (take(4096), take(4096)) else { return Err(format!("step {n}, {case}: no room in VO's memory on the card for the two pages")) };
    let (source_va, destination_va) = (0x0010_2000u64 + 0x2000 * k as u64, 0x0010_3000u64 + 0x2000 * k as u64);
    let pattern: Vec<u8> = (0..1024u32).flat_map(|w| (0x600D_0000 ^ (w + 4096 * k as u32).wrapping_mul(0x9E37_79B1)).to_le_bytes()).collect();
    window.write(&mut io, source, &pattern).map_err(|e| format!("step {n}, {case}: {e}"))?;
    window.write(&mut io, destination, &[0u8; 4096]).map_err(|e| format!("step {n}, {case}: {e}"))?;
    tables.map(&mut take, source_va, source, 1, false).map_err(|e| format!("step {n}, {case}: mapping the source: {e}"))?;
    tables.map(&mut take, destination_va, destination, 1, false).map_err(|e| format!("step {n}, {case}: mapping the destination: {e}"))?;
    for text in put_tables(&mut window, &mut io, &mut written, tables.writes()).map_err(|e| format!("step {n}, {case}: {e}"))? {
        log.say(&format!("  {text}"));
    }
    if flush {
        let (reads, still_busy) = flush_translations(&mut io, tables.root);
        log.say(&format!("  translation cache flushed for the page directory {:#x}: registers 0xb830a0/0xb830a4/0xb830b0 written, done after {reads} read(s){}", tables.root, if still_busy { " (STILL BUSY after 2 s)" } else { "" }));
    } else {
        log.say("  no flush");
    }
    card.check().map_err(|e| format!("step {n}, {case}: {e}"))?;
    log.say(&format!("  source {source:#x} at address {source_va:#x} (a pattern of 4096 bytes), destination {destination:#x} at address {destination_va:#x} (zeroes)"));

    // The copy engine's object on the channel (once).
    if k == 0 {
    let copy_engine = engine.engine_type.saturating_sub(cecopy::NV2080_ENGINE_TYPE_COPY0);
    let reply = line.call(rpc::GSP_RM_ALLOC, &cecopy::alloc_request(own, handle, copy_engine)).map_err(|e| format!("step {n}, {case}: the copy engine's object: {e}"))?;
    let made = rmalloc::alloc_reply(&reply).map_err(|e| format!("step {n}, {case}: the copy engine's object: {e}"))?;
    log.say(&format!("  the copy engine's object is made: {:#010x} (class {:#06x}, copy engine {copy_engine}), status {:#x}", made.object, cecopy::AMPERE_DMA_COPY_B, made.status));
    for text in line.heard.drain(..) {
        log.say(&format!("  {text}"));
    }
    }

    // The commands: bind the class to its subchannel, the copy's eight values, launch.
    let copy = cecopy::Copy { source: source_va, destination: destination_va, pitch: 4096, line_bytes: 4096, lines: 1 };
    let mut push = pushbuf::Pusher::new();
    let (bind_method, bind_value) = cecopy::bind_object();
    let (first, values) = cecopy::copy_methods(&copy).map_err(|e| format!("step {n}, {case}: {e}"))?;
    let (launch_method, launch_value) = cecopy::launch();
    push.methods(pushbuf::SUBCHANNEL_COPY, bind_method, &[bind_value]).map_err(|e| format!("step {n}, {case}: {e}"))?;
    push.methods(pushbuf::SUBCHANNEL_COPY, first, &values).map_err(|e| format!("step {n}, {case}: {e}"))?;
    // nouveau sends the launch in the one-word form; the ordinary form if the value were too wide for it.
    if push.immediate(pushbuf::SUBCHANNEL_COPY, launch_method, launch_value).is_err() {
        push.methods(pushbuf::SUBCHANNEL_COPY, launch_method, &[launch_value]).map_err(|e| format!("step {n}, {case}: {e}"))?;
    }
    log.say(&format!("  {}", cecopy::describe(&copy)));
    log.say(&format!("  commands ({} words): {}", push.words().len(), push.words().iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")));
    // After the empty command at the pushbuffer's start; the GPFIFO's second entry.
    let commands_va = pushbuffer_va + at;
    window.write(&mut io, pushbuffer + at, &push.bytes()).map_err(|e| format!("step {n}, {case}: {e}"))?;
    let entry = chanmem::gpfifo_entry(commands_va, push.words().len() as u32).ok_or(format!("step {n}, {case}: the commands do not fit a GPFIFO entry"))?;
    window.write(&mut io, gpfifo + 8 * (1 + k as u64), &entry).map_err(|e| format!("step {n}, {case}: {e}"))?;
    window.write32(&mut io, userd + chanmem::USERD_GP_PUT, put).map_err(|e| format!("step {n}, {case}: {e}"))?;
    chansubmit::ring_on(&mut io, engine.runlist, chid);
    card.check().map_err(|e| format!("step {n}, {case}: {e}"))?;
    let began = Instant::now();
    let taken = chansubmit::wait_consumed(
        &mut || window.read32(&mut Registers(card), userd + chanmem::USERD_GP_GET).map_err(|e| e.to_string()),
        &mut || began.elapsed().as_micros() as u64,
        put,
        2_000_000,
    );
    // The copy itself runs after the commands are fetched: read the destination until it holds the pattern, 2 s at most.
    let mut result = Vec::new();
    if taken.is_ok() {
        loop {
            result = window.read(&mut io, destination, 4096).map_err(|e| format!("step {n}, {case}: {e}"))?;
            if result == pattern || began.elapsed().as_millis() >= 2000 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let finished = began.elapsed();
    let heard = listen(&mut line, log, 300);
    // The four checks of a job that did not do its work, each with its values.
    let mut heard = heard;
    let fault = |events: &[bootloop::Event]| events.iter().any(|e| matches!(e, bootloop::Event::OsErrorLog(_)) || matches!(e, bootloop::Event::Other { function, .. } if *function == rpc::RC_TRIGGERED || *function == rpc::MMU_FAULT_QUEUED));
    if fault(&heard) {
        // The firmware's own account of a fault (its error log) comes after the first notice.
        heard.extend(listen(&mut line, log, 1500));
    }
    let word = |window: &mut vram::Window, at: u64| window.read32(&mut Registers(card), at).map(|v| format!("{v:#010x}")).unwrap_or_else(|e| format!("unreadable ({e})"));
    log.say("  check 1, is the channel on its run list and scheduled:");
    log.say(&format!("    the firmware answered the bind and the schedule requests with status 0 (step 18); channel {chid} on run list {} ({}); the card fetched the first job's entry (GP_GET 0 -> 1) and {} this one's", engine.runlist, fifoinfo::engine_type_name(engine.engine_type), if taken.is_ok() { "fetched" } else { "did NOT fetch" }));
    log.say("  check 2, the put pointer, the doorbell, the get pointer:");
    log.say(&format!("    USERD at {userd:#x}: GP_PUT reads {}, GP_GET reads {}; doorbell register {:#x} was written {:#010x}", word(&mut window, userd + chanmem::USERD_GP_PUT), word(&mut window, userd + chanmem::USERD_GP_GET), chansubmit::DOORBELL, chansubmit::doorbell_handle_on(engine.runlist, chid)));
    log.say("  check 3, a fault or an error from the copy engine:");
    log.say(&format!("    {} message(s) from the firmware since the job was given; a fault or a stopped channel among them: {}", heard.len(), if fault(&heard) { "YES (they are written out above)" } else { "no" }));
    log.say("  check 4, the semaphore or fence address:");
    log.say(&format!("    this job has none: its launch word is {launch_value:#010x}, where the semaphore type field is NONE and the interrupt type is NONE, and no semaphore method is in the commands; there is no address that could be wrong"));
    log.say("  the card's own record of the fault:");
    for text in fault_record(&mut Registers(card)) {
        log.say(&format!("    {text}"));
    }
    let foreign = foreign_entries(&mut window, &mut Registers(card), &written);
    log.say(&format!("  entries in VO's tables that VO did not write, now: {}", foreign.len()));
    for text in foreign.iter().take(40) {
        log.say(&format!("    {text}"));
    }
    log.say("  what the tables and the instance block hold now:");
    log.say(&format!("    the firmware's entry in VO's table at {managed:#x}: {} {}", word(&mut window, managed + 4), word(&mut window, managed)));
    log.say(&format!("    instance block {instance:#x}: +0x200 {} +0x204 {} +0x208 {} +0x20c {} (VO wrote 0x{:08x} at +0x200)", word(&mut window, instance + 0x200), word(&mut window, instance + 0x204), word(&mut window, instance + 0x208), word(&mut window, instance + 0x20c), (tables.root | 0xC00) as u32));
    let first: Vec<String> = (0..16u64).map(|k| word(&mut window, instance + 4 * k)).collect();
    log.say(&format!("    instance block, first 16 words: {}", first.join(" ")));
    let took = taken.map_err(|e| format!("step {n}, {case}: the card did not take the commands: {e}"))?;
    log.say(&format!("  the card took the commands: GP_GET reached {put} after {took} microseconds"));
    let same = result.iter().zip(&pattern).filter(|(a, b)| a == b).count();
    let untouched = result.iter().all(|b| *b == 0);
    if result != pattern && k == 1 {
        log.say(&format!("  the destination holds {same} of 4096 bytes of the pattern after {} ms{}", finished.as_millis(), if untouched { " (still all zeroes: the copy did not run)" } else { "" }));
        verdict = "with the flush the copy ran, without it the copy did not: the missing flush of the translation cache was the cause".into();
        break;
    }
    if result != pattern {
        return Err(format!("step {n}, {case}: after {} ms the destination holds {same} of 4096 bytes of the pattern{}; its first words: {:02x?}", finished.as_millis(), if untouched { " (it is still all zeroes: the copy did not run)" } else { "" }, &result[..16.min(result.len())]));
    }
    let back = window.read(&mut io, source, 4096).map_err(|e| format!("step {n}, {case}: {e}"))?;
    log.say(&format!("  the destination holds the pattern, all 4096 bytes, within {} ms; the source is {}", finished.as_millis(), if back == pattern { "unchanged" } else { "CHANGED" }));
    if k == 0 {
        log.say("THE CARD DID WORK FOR VO: its copy engine copied a page, asked by VO's own driver code.");
    } else {
        verdict = "the copy ran with the flush and without it: the flush is not what decides it on this card".into();
    }
    }
    log.say(&format!("  the experiment's outcome: {verdict}"));

    let n = begin(log, "a second channel, on the graphics engine, for the compute work to come");
    let Some(gr) = engines.iter().find(|e| name(e).starts_with("GR")) else {
        return Err(format!("step {n}: the firmware named no graphics engine"));
    };
    // Channel 1: the handle of a channel is made of its number, and channel 0 is the copy channel's.
    let gr_chid = 1u32;
    let mut zeroed = |what: &str| -> R<u64> {
        let at = take(4096).ok_or(format!("no room in VO's memory on the card for {what}"))?;
        window.write(&mut io, at, &[0u8; 4096]).map_err(|e| format!("{what}: {e}"))?;
        Ok(at)
    };
    let (gr_instance, gr_gpfifo, gr_pushbuffer) = (
        zeroed("the instance block").map_err(|e| format!("step {n}: {e}"))?,
        zeroed("the GPFIFO").map_err(|e| format!("step {n}: {e}"))?,
        zeroed("the pushbuffer").map_err(|e| format!("step {n}: {e}"))?,
    );
    let gr_userd = chanmem::userd_address(userd_page, gr_chid);
    let (gr_gpfifo_va, gr_pushbuffer_va) = (0x0011_0000u64, 0x0011_1000u64);
    tables.map(&mut take, gr_gpfifo_va, gr_gpfifo, 1, false).map_err(|e| format!("step {n}: mapping the GPFIFO: {e}"))?;
    tables.map(&mut take, gr_pushbuffer_va, gr_pushbuffer, 1, false).map_err(|e| format!("step {n}: mapping the pushbuffer: {e}"))?;
    for text in put_tables(&mut window, &mut io, &mut written, tables.writes()).map_err(|e| format!("step {n}: {e}"))? {
        log.say(&format!("  {text}"));
    }
    for (offset, word) in chanmem::join(tables.root, 1 << 47) {
        window.write32(&mut io, gr_instance + offset, word).map_err(|e| format!("step {n}: {e}"))?;
    }
    let (reads, still_busy) = flush_translations(&mut io, tables.root);
    log.say(&format!("  translation cache flushed, done after {reads} read(s){}", if still_busy { " (STILL BUSY after 2 s)" } else { "" }));
    let gr_method_at = method_at + (method_bytes as usize).div_ceil(4096) * 4096;
    if gr_method_at as u64 + method_bytes > i.dma_len {
        return Err(format!("step {n}: no room in the driver's memory for a second method buffer at offset {gr_method_at:#x}"));
    }
    Memory(card).write(gr_method_at, &vec![0u8; method_bytes as usize]);
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    let gr_channel = chanalloc::Channel {
        chid: gr_chid,
        engine_type: gr.engine_type,
        runq: 0,
        privileged: true,
        vaspace: space,
        gpfifo_va: gr_gpfifo_va,
        gpfifo_bytes: 4096,
        instance: gr_instance,
        instance_bytes: chanmem::INSTANCE_BYTES,
        userd: gr_userd,
        userd_bytes: chanmem::USERD_BYTES,
        method_buffer: i.dma_physical + gr_method_at as u64,
        method_buffer_bytes: method_bytes,
    };
    let gr_handle = chanalloc::handle(gr_chid);
    let requests = chansession::Requests {
        channel: rmalloc::alloc(own, own_device, gr_handle, chanalloc::AMPERE_CHANNEL_GPFIFO_A, &chanalloc::alloc_params(&gr_channel)),
        bind: rmctrl::control(own, gr_handle, chanalloc::NVA06F_CTRL_CMD_BIND, &chanalloc::bind_params(gr.engine_type)),
        schedule: rmctrl::control(own, gr_handle, chanalloc::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &chanalloc::schedule_params(true)),
    };
    log.say(&format!("  channel {gr_chid} on {} (engine type {}, run list {}), handle {gr_handle:#010x}; instance block {gr_instance:#x}, USERD {gr_userd:#x}, GPFIFO {gr_gpfifo:#x} at {gr_gpfifo_va:#x}, pushbuffer {gr_pushbuffer:#x} at {gr_pushbuffer_va:#x}", name(gr), gr.engine_type, gr.runlist));
    let mut said: Vec<String> = Vec::new();
    let made = chansession::run(&mut line, &requests, &mut |text: &str| said.push(text.to_string()));
    for text in said.iter() {
        log.say(&format!("  {text}"));
    }
    line.heard.clear();
    made.map_err(|e| format!("step {n}: {e}"))?;
    log.say("VO HAS A CHANNEL ON THE GRAPHICS ENGINE.");

    let n = begin(log, "the graphics engine's context: its buffers on the card, handed to the firmware; then a 3D object and a compute object");
    // The requests about a channel's context go to the subdevice of the address space's own device.
    let own_subdevice = rmobjects::subdevice_handle(own);
    let reply = line.call(rpc::GSP_RM_ALLOC, &rmalloc::alloc(own, own_device, own_subdevice, rmobjects::NV20_SUBDEVICE_0, &rmobjects::subdevice_params())).map_err(|e| format!("step {n}: the subdevice: {e}"))?;
    let made = rmalloc::alloc_reply(&reply).map_err(|e| format!("step {n}: the subdevice: {e}"))?;
    log.say(&format!("  the subdevice of the address space's device is made: {:#010x}, status {:#x}", made.object, made.status));
    let request = rmctrl::control(inner_client, inner_subdevice, grinfo::GET_CONTEXT_BUFFERS_INFO, &grinfo::info_request());
    let reply = line.call(rpc::GSP_RM_CONTROL, &request).map_err(|e| format!("step {n}: the context buffers' sizes: {e}"))?;
    let reply = rmctrl::control_reply(&reply).map_err(|e| format!("step {n}: the context buffers' sizes: {e}"))?;
    let buffers = grinfo::info_reply(reply.params).map_err(|e| format!("step {n}: {e}"))?;
    for text in grinfo::describe(&buffers) {
        log.say(&format!("  {text}"));
    }
    line.heard.clear();
    // Each buffer: memory on the card, and (but for the one that stays unmapped) pages in VO's
    // address space, privileged, read-only where the firmware's table says so. They are not
    // cleared here: the firmware initialises the ones it marks so.
    let mut entries: Vec<grpromote::Entry> = Vec::new();
    let mut next_va = 0x0100_0000u64;
    let mut total = 0u64;
    for b in buffers.iter().filter(|b| b.size > 0) {
        let pages = b.size.div_ceil(4096);
        let Some(at) = take((pages * 4096) as usize) else { return Err(format!("step {n}: no room in VO's memory on the card for the {} buffer of {} bytes", b.name, b.size)) };
        let mapped = if grpromote::must_stay_unmapped(b.buffer_id, true) {
            None
        } else {
            let step = b.align.max(4096);
            let va = next_va.div_ceil(step) * step;
            tables.map_with(&mut take, va, at, pages, b.read_only, true).map_err(|e| format!("step {n}: mapping the {} buffer: {e}", b.name))?;
            next_va = va + pages * 4096;
            Some(va)
        };
        total += pages * 4096;
        log.say(&format!("  {} (id {}): {} bytes at {at:#x}{}{}", b.name, b.buffer_id, b.size, mapped.map_or(String::from(", not mapped"), |va| format!(", at address {va:#x}")), if b.read_only { ", read-only" } else { "" }));
        entries.push(grpromote::entry_for(b.buffer_id, b.size, at, mapped, b.init, true).map_err(|e| format!("step {n}: {e}"))?);
    }
    let wrote = put_tables(&mut window, &mut io, &mut written, tables.writes()).map_err(|e| format!("step {n}: {e}"))?;
    let (reads, still_busy) = flush_translations(&mut io, tables.root);
    card.check().map_err(|e| format!("step {n}: {e}"))?;
    log.say(&format!("  {} buffers, {} KiB in all; {} page tables written; translation cache flushed, done after {reads} read(s){}", entries.len(), total / 1024, wrote.len(), if still_busy { " (STILL BUSY after 2 s)" } else { "" }));
    let promote = grpromote::params(own, gr_handle, &entries).map_err(|e| format!("step {n}: {e}"))?;
    let requests = grsession::Requests {
        promote: rmctrl::control(own, own_subdevice, grpromote::PROMOTE_CTX, &promote),
        threed: grobjects::threed_request(own, gr_handle),
        compute: grobjects::compute_request(own, gr_handle),
    };
    let mut said: Vec<String> = Vec::new();
    let made = grsession::run(&mut line, &requests, &mut |text: &str| said.push(text.to_string()));
    for text in said.iter().chain(&line.heard) {
        log.say(&format!("  {text}"));
    }
    line.heard.clear();
    let _ = listen(&mut line, log, 300);
    made.map_err(|e| format!("step {n}: {e}"))?;
    log.say("THE FIRMWARE TOOK THE GRAPHICS CONTEXT AND MADE A COMPUTE OBJECT ON VO'S CHANNEL.");

    let n = begin(log, "a compute kernel of VO's own (an experiment in six launches)");
    // The first try on the real card (run 14): the card took the launch commands, said
    // nothing, and the kernel's value was not in memory. Nothing told which part was at
    // fault. So two launches, each with a completion mark: the launch descriptor can ask the
    // card to write a word of its own to memory when the job is done (RELEASE0), whatever
    // the kernel's code does.
    //   launch 1: a kernel of one instruction, EXIT.
    //   launch 2: the kernel that stores a value, then EXIT.
    // Mark 1 missing: the launch itself (descriptor, commands, context) is at fault, and the
    // run says nothing about the code. Mark 1 there, mark 2 or the value missing: the store
    // kernel's instructions are at fault.
    let mut zeroed = |what: &str| -> R<u64> {
        let at = take(4096).ok_or(format!("no room in VO's memory on the card for {what}"))?;
        window.write(&mut io, at, &[0u8; 4096]).map_err(|e| format!("{what}: {e}"))?;
        Ok(at)
    };
    let (code, descriptor, result) = (
        zeroed("the kernels' code").map_err(|e| format!("step {n}: {e}"))?,
        zeroed("the launch descriptors").map_err(|e| format!("step {n}: {e}"))?,
        zeroed("the result page").map_err(|e| format!("step {n}: {e}"))?,
    );
    let (code_va, descriptor_va, result_va) = (0x0020_0000u64, 0x0020_1000u64, 0x0020_2000u64);
    for (va, at, what) in [(code_va, code, "the code"), (descriptor_va, descriptor, "the descriptors"), (result_va, result, "the result page")] {
        tables.map(&mut take, va, at, 1, false).map_err(|e| format!("step {n}: mapping {what}: {e}"))?;
    }
    let wrote = put_tables(&mut window, &mut io, &mut written, tables.writes()).map_err(|e| format!("step {n}: {e}"))?;
    let (reads, still_busy) = flush_translations(&mut io, tables.root);
    log.say(&format!("  code {code:#x} at {code_va:#x}, descriptors {descriptor:#x} at {descriptor_va:#x}, result page {result:#x} at {result_va:#x}; {} page table(s) written, translation cache flushed after {reads} read(s){}", wrote.len(), if still_busy { " (STILL BUSY after 2 s)" } else { "" }));

    // MW(hi:lo) of a descriptor, as the class header numbers its bits.
    let set_bits = |q: &mut [u8], hi: u32, lo: u32, v: u64| {
        for k in 0..=(hi - lo) {
            let bit = (lo + k) as usize;
            if let Some(byte) = q.get_mut(bit / 8) {
                *byte = *byte & !(1 << (bit % 8)) | (((v >> k) & 1) as u8) << (bit % 8);
            }
        }
    };
    // What the runs on the real card have shown so far:
    //   run 15: EXIT alone runs (its completion mark is written).
    //   run 17: one MOV and EXIT runs. A kernel written into the code page after the card has
    //           run code from that page is stopped ("Illegal Instruction Encoding"), even the
    //           EXIT known to be legal: the card runs what it fetched before. So every kernel
    //           is written before the first launch.
    //   run 17: the store kernel runs to its end without an exception and the word at its
    //           target changes, but to 0xce68ad2b, not to the value in the data register.
    //   run 18: the minions' diagnosis (the delay of one cycle in the scheduling word) did not
    //           hold: with sm70's own word (delay 15) the store wrote 0xda23efc9, with a delay
    //           of 1 it wrote 0xce68bd23 at +4 (run 17: 0xce68ad2b at +0). A kernel written
    //           late runs when INVALIDATE_SHADER_CACHES is sent before it.
    //   run 19: A STORE KERNEL OF VO'S OWN STORED ITS VALUE: R2 = 0x7a600002 stored at the
    //           base + 8 was in memory, and so was the address register R0 stored at the
    //           base + 12. The kernels storing 0x600dc0de at the base + 0 wrote other words
    //           (0x9a23efc9, 0xebf9f7b7 at another base, 0xdff3e24f with a read barrier).
    //   run 20: neither the value nor the offset decides: all five stores came out wrong,
    //           also the form that worked in run 19 (0x7a600002 at base + 8), and 0x00000001
    //           left the word zero. What the two stores that worked in run 19 had, and no
    //           store that failed has had: the data register was written two or more
    //           instructions before the store (R2 eight MOVs earlier; R0 with MOV R1 between).
    //           In every failed store, MOV R2 is the instruction right before the store.
    //   run 21: with MOV R2 first (MOV R0 and MOV R1 between it and the store) the value was
    //           stored; with MOV R3 between, the value was stored too, and the card then
    //           stopped the channel with "Out Of Range Register": the launch gave a register
    //           count of 5, which leaves R0..R2 (two are the hardware's own). So the count
    //           here is now the highest register used + 1 + 2.
    // sm70::store_program now puts the value's MOV first. This run launches it, repeats the
    // failing form, and asks what kind of instruction between the MOV and the store is enough.
    // Each kernel stores a value of its own (0x7a60000k at word k). All are written first.
    //   1. EXIT
    //   2. sm70::store_program (MOV R2, MOV R0, MOV R1, the store): 0x600dc0de at word 0
    //   3. MOV R0, MOV R1, MOV R2, the store                   (nothing between: the failing form)
    //   4. MOV R0, MOV R1, MOV R2, MOV R2 again, the store     (the same MOV twice)
    //   5. MOV R0, MOV R1, MOV R2, MOV R3, the store           (as in run 21, register count 6)
    //   6. MOV R0, MOV R1, MOV R2, NOP, the store              (NOP has never run on the card)
    let answer = 0x600D_C0DEu32;
    let e = |e: sm70::Error| format!("step {n}: the kernel: {e}");
    let kernel = |word: u64, order: &str| -> R<(Vec<u32>, u32)> {
        let (target, value) = (result_va + 4 * word, 0x7A60_0000 | word as u32);
        let mut words: Vec<u32> = Vec::new();
        for c in order.chars() {
            match c {
                '0' => words.extend(sm70::mov_imm(0, target as u32).map_err(e)?),
                '1' => words.extend(sm70::mov_imm(1, (target >> 32) as u32).map_err(e)?),
                '2' => words.extend(sm70::mov_imm(2, value).map_err(e)?),
                '3' => words.extend(sm70::mov_imm(3, 0x0BAD_0003).map_err(e)?),
                'n' => words.extend(sm70::nop()),
                _ => words.extend(sm70::store_global_32(0, 2, 0).map_err(e)?),
            }
        }
        words.extend(sm70::exit());
        Ok((words, value))
    };
    let forms = [
        ("launch 3, nothing between MOV R2 and the store (the failing form)", 3u64, "012s"),
        ("launch 4, MOV R2 twice, then the store", 4, "0122s"),
        ("launch 5, MOV R3 between MOV R2 and the store", 5, "0123s"),
        ("launch 6, a NOP between MOV R2 and the store", 6, "012ns"),
    ];
    let mut launches: Vec<(&str, Vec<u32>, Option<(u64, u32)>)> = vec![
        ("launch 1, EXIT alone", sm70::exit().to_vec(), None),
        ("launch 2, sm70's store kernel (MOV R2, MOV R0, MOV R1, the store)", sm70::store_program(result_va, answer).map_err(e)?, Some((0, answer))),
    ];
    for (what, word, order) in forms {
        let (program, value) = kernel(word, order)?;
        launches.push((what, program, Some((4 * word, value))));
    }
    const WRITTEN_LATE: usize = usize::MAX;
    for (k, (what, program, _)) in launches.iter().enumerate() {
        if k != WRITTEN_LATE {
            window.write(&mut io, code + 0x200 * k as u64, &sm70::code_bytes(program)).map_err(|e| format!("step {n}, {what}: {e}"))?;
        }
    }
    let mut outcomes: Vec<String> = Vec::new();
    let mut stored = true;
    for (k, (what, program, expects)) in launches.iter().enumerate() {
        log.say(&format!("  -- {what} --"));
        let at = 0x200 * k as u64;
        for text in sm70::describe(program) {
            log.say(&format!("  {text}"));
        }
        if k == WRITTEN_LATE {
            window.write(&mut io, code + at, &sm70::code_bytes(program)).map_err(|e| format!("step {n}, {what}: {e}"))?;
        }
        let launch = qmd::Launch {
            program_address: code_va + at,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            registers: if k == 4 { sm70::REGISTER_COUNT + 1 } else { sm70::REGISTER_COUNT },
            shared_bytes: 0,
            local_bytes: 0,
            call_return_stack_bytes: 0,
            constant_buffers: Vec::new(),
            max_warps_per_sm: 0,
        };
        let mut described = qmd::build(&launch).map_err(|e| format!("step {n}, {what}: the launch descriptor: {e}"))?;
        // The completion mark (clc6c0qmd.h, QMDV03_00_RELEASE0_*): one word, written into the
        // result page at 0x100, 0x200, ... when the job is done. Run 15 showed it works.
        let mark_va = result_va + 0x100 * (k as u64 + 1);
        let mark = 0xD0E0_0001u32 + k as u32;
        set_bits(&mut described, 799, 768, mark_va & 0xFFFF_FFFF);
        set_bits(&mut described, 807, 800, mark_va >> 32);
        set_bits(&mut described, 823, 823, 1);
        set_bits(&mut described, 831, 830, 1);
        set_bits(&mut described, 863, 832, mark as u64);
        window.write(&mut io, descriptor + at, &described).map_err(|e| format!("step {n}, {what}: {e}"))?;

        let mut words = if k == 0 { dispatch::init_words(generation.classes.compute).map_err(|e| format!("step {n}, {what}: {e}"))? } else { Vec::new() };
        if k == WRITTEN_LATE {
            // clc6c0.h: NVC6C0_INVALIDATE_SHADER_CACHES 0x021c, INSTRUCTION 0:0.
            words.push(pushbuf::incrementing(dispatch::SUBCHANNEL_COMPUTE, 0x021C, 1).map_err(|e| format!("step {n}, {what}: {e}"))?);
            words.push(1);
        }
        words.extend(dispatch::launch_words(descriptor_va + at).map_err(|e| format!("step {n}, {what}: {e}"))?);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        window.write(&mut io, gr_pushbuffer + at, &bytes).map_err(|e| format!("step {n}, {what}: {e}"))?;
        let entry = chanmem::gpfifo_entry(gr_pushbuffer_va + at, words.len() as u32).ok_or(format!("step {n}, {what}: the commands do not fit a GPFIFO entry"))?;
        window.write(&mut io, gr_gpfifo + 8 * k as u64, &entry).map_err(|e| format!("step {n}, {what}: {e}"))?;
        let put = 1 + k as u32;
        window.write32(&mut io, gr_userd + chanmem::USERD_GP_PUT, put).map_err(|e| format!("step {n}, {what}: {e}"))?;
        chansubmit::ring_on(&mut io, gr.runlist, gr_chid);
        card.check().map_err(|e| format!("step {n}, {what}: {e}"))?;
        let began = Instant::now();
        let taken = chansubmit::wait_consumed(
            &mut || window.read32(&mut Registers(card), gr_userd + chanmem::USERD_GP_GET).map_err(|e| e.to_string()),
            &mut || began.elapsed().as_micros() as u64,
            put,
            2_000_000,
        );
        let (mut mark_read, mut value_read) = (0u32, 0u32);
        if taken.is_ok() {
            loop {
                mark_read = window.read32(&mut io, result + 0x100 * (k as u64 + 1)).map_err(|e| format!("step {n}, {what}: {e}"))?;
                if let Some((offset, _)) = expects {
                    value_read = window.read32(&mut io, result + offset).map_err(|e| format!("step {n}, {what}: {e}"))?;
                }
                let done = mark_read == mark && expects.map_or(true, |(_, value)| value_read == value);
                if done || began.elapsed().as_millis() >= 1000 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let finished = began.elapsed();
        // The SM's own exception registers (only read; the firmware may have cleared them):
        // warp ESR, global ESR and the program counter, for GPC 0 and GPC 1, TPC 0, SM 0.
        if mark_read != mark {
            let r: Vec<String> = [0x50_4730u32, 0x50_4734, 0x50_4738, 0x50_473C, 0x50_C730, 0x50_C734, 0x50_C738, 0x50_C73C].iter().map(|a| format!("{a:#x}={:#x}", io.read32(*a))).collect();
            log.say(&format!("  the SM's exception registers right after: {}", r.join(" ")));
        }
        // The firmware's account of an exception comes up to a second after it.
        let heard = listen(&mut line, log, 1500);
        let stopped = heard.iter().any(|e| matches!(e, bootloop::Event::OsErrorLog(_)) || matches!(e, bootloop::Event::Other { function, .. } if *function == rpc::RC_TRIGGERED || *function == rpc::MMU_FAULT_QUEUED));
        if let Err(e) = &taken {
            log.say(&format!("  the card did NOT take the commands: {e}"));
        }
        if expects.is_some() {
            let page: Vec<String> = (0..16u64).map(|w| format!("{:08x}", window.read32(&mut io, result + 4 * w).unwrap_or(u32::MAX))).collect();
            log.say(&format!("  the result page's first 16 words: {}", page.join(" ")));
        }
        let finished_job = mark_read == mark;
        let value_ok = expects.map(|(_, value)| value_read == value);
        let outcome = format!(
            "{what}: {}{}{}",
            if finished_job { "launched and finished" } else { "did NOT finish" },
            match (expects, value_ok) {
                (Some((_, value)), Some(true)) => format!("; the value {value:#010x} IS in memory"),
                (Some((_, value)), _) => format!("; memory reads {value_read:#010x}, not {value:#010x}"),
                _ => String::new(),
            },
            if stopped { "; the card stopped the channel" } else { "" }
        );
        log.say(&format!("  after {} ms: {outcome}", finished.as_millis()));
        outcomes.push(outcome);
        // The run's verdict is launch 2's: sm70's own store kernel. The rest are measurements.
        if k == 1 && (value_ok != Some(true) || stopped) || taken.is_err() {
            stored = false;
        }
        if taken.is_err() || stopped {
            break;
        }
    }
    log.say("  the experiment's outcome:");
    for text in &outcomes {
        log.say(&format!("    {text}"));
    }
    if outcomes.len() < launches.len() {
        log.say(&format!("    ({} launch(es) not tried: the channel was stopped before them)", launches.len() - outcomes.len()));
    }
    if !stored {
        return Err(format!("step {n}: sm70's store kernel did not store its value (see the experiment's outcome above)"));
    }
    log.say("VO'S OWN MACHINE CODE RAN ON THE CARD AND DID ITS WORK: a compute kernel assembled by VO, launched by VO's own driver, stored its value in the card's memory.");
    Ok(())
}

pub fn run(args: &[String]) -> R<()> {
    let card = Card::open()?;
    if args.first().map(String::as_str) == Some("boot") {
        if !args.iter().any(|a| a == "--yes") {
            println!("`vi0os card boot --yes` starts NVIDIA's GSP firmware on the card. NVIDIA's own driver must not be using the card.");
            return Ok(());
        }
        let mut log = Log::open("boot.txt");
        let i = card.info;
        log.say(&format!("VO: starting the GSP firmware on 10de:{:04x} at {:02x}:{:02x}.{}, BAR0 {:#x}, through VO's own driver", i.device_id, i.bus, i.device, i.function, i.bar0_physical));
        let outcome = boot(&card, &mut log, args.iter().any(|a| a == "--without-flush"));
        match &outcome {
            Ok(()) => log.say("RESULT: every step succeeded."),
            Err(e) => log.say(&format!("STOPPED: {e}")),
        }
        log.say("The card's state now:");
        log.say(state(&mut Registers(&card)).trim_end());
        for line in gspcore::describe(&mut Registers(&card)) {
            log.say(&format!("  {line}"));
        }
        println!("The log is in logs\\hw\\boot.txt.");
        return outcome;
    }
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
