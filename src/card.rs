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
use vi0_arch::{fpbench, fpfill, fpkernels, fpmatmul, grinfo, grobjects, grpromote, grsession, kernels, launch, sm70, sm70fp, sm70ops, sm70sched, sm70timed};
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
const OP_BRIDGE_CONFIG_READ32: u32 = 8;
const OP_BRIDGE_CONFIG_WRITE32: u32 = 9;
const OP_SIBLING_CONFIG_READ32: u32 = 10;
const OP_SIBLING_CONFIG_WRITE32: u32 = 11;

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
/// Pages of the kernels' code and of the launch descriptors for the mode the command line asks
/// for. Both regions are mapped from 0x200000 upwards and must end below 0x1000000, where the
/// graphics context's buffers are mapped (run 41 stopped at exactly that, after the card had been
/// started: `boot` therefore checks it with `launch_pages_fit` before it touches the card).
fn launch_pages() -> (u64, u64) {
    let has = |flag: &str| std::env::args().any(|a| a == flag);
    let light = has("--lightning") || has("--matmul20") || has("--champmm") || has("--champ-tickets") || has("--sniper") || has("--sniper-split") || has("--sniper-body") || has("--ccommander") || has("--trace-tile") || has("--scout");
    let fed = has("--fed-one") || has("--fed-decode") || has("--feed-time") || has("--bench-fed");
    let lightning = light || has("--lightning-one") || has("--lightning1");
    let decode = has("--decode") || has("--lossless-one") || has("--lossless-fix");
    let (full, proper, bench, steady, stable, peak) = (has("--full"), has("--proper"), has("--bench"), has("--steady"), has("--bench-stable"), has("--peak"));
    let code = if has("--lossless-fix") { 1200 } else if full { 900 } else if light { 1400 } else if fed && lightning { 1200 } else if proper || bench || steady || stable || fed || lightning || decode { 400 } else { 80 };
    let descriptors = if light { 600 } else if fed && lightning { 1800 } else if lightning { 2400 } else if stable || fed || decode { 600 } else if bench || full || steady || peak { 400 } else if proper { 80 } else { 20 };
    (code, descriptors)
}

/// The launch regions' end (0x200000 + the code, the descriptors and up to 64 pages of small arrays and commands) must be below 0x1000000.
fn launch_pages_fit() -> R<()> {
    let (code, descriptors) = launch_pages();
    let end = 0x0020_0000u64 + 4096 * (code + descriptors + 64);
    if end > 0x0100_0000 {
        return Err(format!("the kernels' code ({code} pages) and the launch descriptors ({descriptors} pages) would end at {end:#x}, past 0x1000000 where the graphics context's buffers are mapped: nothing was done to the card"));
    }
    Ok(())
}

fn boot(card: &Card, log: &mut Log, experiment: bool) -> R<()> {
    launch_pages_fit()?;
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

    let n = begin(log, "compute kernels of VO's own: integers (run 23's six), then floating point: a fused multiply-add over an array and matrix products");
    // What runs 14 to 22 on the real card settled (docs/GPU.md), now in the driver's modules:
    //   - the launch path is vi0_arch::launch: code bytes, the launch descriptor with its
    //     completion mark, and the commands, with INVALIDATE_SHADER_CACHES when code is new;
    //   - a NOP stands right before every store (a store right after the MOV of its data
    //     register wrote another word, 12 times of 12);
    //   - the register count is the highest register used + 1 + 2.
    // New in this run, never run on the card before: the scheduling words by NAK's serial
    // rule (vi0_arch::sm70sched), IADD3, SHL, LDG, S2R, ISETP and BRA (vi0_arch::sm70ops), and
    // the two kernels of vi0_arch::kernels. The launches go from the known to the new, one
    // new thing at a time where that is possible, because the card stops the channel at the
    // first exception and says little about why.
    // Run 23: all six of those launches were right. New in this run, never run on the card:
    // FFMA, IMAD, ISETP of two registers, MOV of a register and the y indices
    // (vi0_arch::sm70fp), and the kernels scale_add and matmul (vi0_arch::fpkernels). Their
    // results are compared bit for bit with the same sums done on the processor with
    // f32::mul_add in the same order.
    // The regions: (name, pages). Each lies in the card's memory in one piece and is mapped
    // at the next address from 0x200000 on.
    // `--proper`: the sustained run of Disguised Bits (many launches of every way); `--tickets`: its first run.
    let proper = std::env::args().any(|a| a == "--proper");
    // `--bench`: the trusted benchmark: chains of over a hundred launches timed by the card's own clock.
    let bench = std::env::args().any(|a| a == "--bench");
    // `--full`: the full benchmark: square matrix products of 4096 and 8192, three kernels, best settings.
    let full = std::env::args().any(|a| a == "--full");
    // `--peak`: what the card sustains against its maximum: multiply-adds on registers only.
    let peak = std::env::args().any(|a| a == "--peak");
    // `--steady`: each kernel run without a pause for over a minute at 8192 x 8192, sampled every second.
    let steady = std::env::args().any(|a| a == "--steady");
    // `--bench-stable`: THE FIXED METHOD (scripts/bench_stable.ps1). Do not change what it measures or how.
    let stable = std::env::args().any(|a| a == "--bench-stable");
    // `--bench-fed`: the gladiators on top of the 4-chain multiply-add loop, measured the way bench_stable measures.
    // `--fed-one`: only the 4-bit gladiator feeding the 4-chain loop (each weight used 64 times), at 8192 x 8192.
    let fed_one = std::env::args().any(|a| a == "--fed-one");
    // `--fed-decode`: the gladiators DECODING on the 4-chain loop: every weight comes from a ticket loaded from memory and is used ONCE (2-, 4- and 8-bit tickets), at 8192 x 8192.
    let fed_decode = std::env::args().any(|a| a == "--fed-decode");
    // `--feed-time`: the 2-bit gladiator feeding the 4-chain loop, with the time of each stage counted inside the kernel: before and after the byte table, each weight used once and 64 times.
    let feed_time = std::env::args().any(|a| a == "--feed-time");
    let fed = fed_one || fed_decode || feed_time || std::env::args().any(|a| a == "--bench-fed");
    // `--lightning1`: Lightning step 1, the register-tiled float product (`tilemm`), measured the way bench_stable measures.
    // `--lightning`: the Lightning matmul (`lightmm`) at 8192: its settings tried (the autotuner), then the best measured the way bench_stable measures.
    // `--matmul20`: the WIDE Lightning matmul (A transposed in shared memory, 128-bit shared loads), no work queue: a small autotune, the best measured as bench_stable measures; a failed verification stops the run.
    let matmul20 = std::env::args().any(|a| a == "--matmul20");
    // `--champmm`: the matrix product built on the champion loop (`champmm`): a small autotune, the best measured as bench_stable measures; a failed verification stops the run.
    // `--champ-tickets`: the same product with W as 2-bit gladiator tickets, every weight opened once a block of C.
    let champ_tickets = std::env::args().any(|a| a == "--champ-tickets");
    let champ = champ_tickets || std::env::args().any(|a| a == "--champmm");
    let light = matmul20 || champ || std::env::args().any(|a| a == "--lightning");
    // `--lightning-one`: only the 8 x 8 tile in blocks of 16 x 16 at 8192 (one kernel, one size).
    let lightning_one = std::env::args().any(|a| a == "--lightning-one");
    // `--scout`: Sniper Gun step 1, the scout run: the champion loop and the product on it (`champmm`), each with and without the stage timing; measured as bench_stable measures.
    let scout = std::env::args().any(|a| a == "--scout");
    // `--sniper`: the Sniper Gun (`snipermm`): its autotune list, each setting 12 launches checked against the processor, then the best measured as bench_stable measures, and the best again with the stage timing.
    // `--sniper-split`: run 54's Sniper Gun (split columns, interleaved loads) with the three fixes of the register-bank diagnosis added in turn (banks, reuse, pinned scoreboards), each with and without the stage timing (scripts/sniper_fix.ps1).
    let sniper_body = std::env::args().any(|a| a == "--sniper-body");
    // `--ccommander`: the CCommander, run 55's Sniper Gun with fixes 4 and 5 (free VRAM loads: no global load waits on the tile's other global loads; stay: bit 109 on the multiply-adds), untimed (scripts/ccommander.ps1).
    let ccommander = std::env::args().any(|a| a == "--ccommander");
    // `--trace-tile`: run 55's Sniper Gun and the champion, each untraced and with the in-kernel trace of every tile (round) of its loop (scripts/trace_tile.ps1).
    let trace_tile = std::env::args().any(|a| a == "--trace-tile");
    let sniper_split = sniper_body || ccommander || std::env::args().any(|a| a == "--sniper-split");
    let sniper = sniper_split || trace_tile || std::env::args().any(|a| a == "--sniper");
    let lightning = lightning_one || light || scout || sniper || std::env::args().any(|a| a == "--lightning1");
    // `--decode`: the decode shape (matrix times vector) with plain floats and with gladiator tickets of 2, 4 and 8 bits, measured the way bench_stable measures.
    // `--lossless-one`: ONE kernel at ONE size: the lossless 16-bit gladiator (BF16, the exponent Huffman-coded) in the decode shape, 8192 x 8192 times a vector.
    let lossless_one = std::env::args().any(|a| a == "--lossless-one");
    // `--lossless-fix`: the lossless gladiators with the feeding fix: on the 4-chain loop (`lossloop`), and the decode GEMV (`gemvseg`) beside the same kernel on uncompressed BF16.
    let lossless_fix = std::env::args().any(|a| a == "--lossless-fix");
    let decode = lossless_one || lossless_fix || std::env::args().any(|a| a == "--decode");
    // `--queue-probe`: six small kernels that ask the card about the parts of the Lightning work queue (the atomic add, instructions with a predicate).
    let queue_probe = std::env::args().any(|a| a == "--queue-probe");
    let (code_pages, descriptor_pages) = launch_pages();
    let regions: [(&str, u64); 15] = [
        ("the kernels' code", code_pages), ("the launch descriptors", descriptor_pages), ("the result page", 1), ("array a", 1), ("array b", 1), ("array out", 1),
        ("array x", 1), ("array y", 1), ("array alpha*x+y", 1), ("matrix A (4x3)", 1), ("matrix B (3x8)", 1), ("matrix C (4x8)", 1),
        ("matrix A (64x64)", 4), ("matrix B (64x64)", 4), ("matrix C (64x64)", 4),
    ];
    let base_va = 0x0020_0000u64;
    let mut at = [0u64; 15];
    let mut va = [0u64; 15];
    let mut next_va = base_va;
    for (k, (what, pages)) in regions.iter().enumerate() {
        let bytes = 4096 * *pages as usize;
        at[k] = take(bytes).ok_or(format!("step {n}: no room in VO's memory on the card for {what}"))?;
        window.write(&mut io, at[k], &vec![0u8; bytes]).map_err(|e| format!("step {n}: {what}: {e}"))?;
        va[k] = next_va;
        next_va += 4096 * pages;
    }
    for (k, (what, pages)) in regions.iter().enumerate() {
        tables.map(&mut take, va[k], at[k], *pages, false).map_err(|e| format!("step {n}: mapping {what}: {e}"))?;
    }
    let [code, descriptor, result, array_a, array_b, array_out, x_at, y_at, f_at, sa_at, sb_at, sc_at, ba_at, bb_at, bc_at] = at;
    let [code_va, descriptor_va, result_va, a_va, b_va, out_va, x_va, y_va, f_va, sa_va, sb_va, sc_va, ba_va, bb_va, bc_va] = va;
    // The launch commands of this step (the channel's own pushbuffer page holds too few
    // launches), zeroed; and the matrices of the baseline, three for each size, NOT zeroed (the
    // host writes a word at a time: 252 MiB would take minutes; the card fills A and B itself
    // and writes every element of C).
    // They go at 0x10000000 (256 MiB) upwards: above the graphics context's buffers (mapped from
    // 0x1000000 to about 0x6700000) and below 0x100000000, where the range the firmware manages
    // begins (vaspace::SPLIT_VAS_SERVER_RM_MANAGED_VA_START).
    const SIZES: [u32; 3] = [1024, 2048, 4096];
    let mut placed: Vec<(u64, u64)> = Vec::new();
    next_va = 0x1000_0000;
    for k in 0..1 + 3 * SIZES.len() {
        let (what, pages) = if k == 0 { ("the launch commands".to_string(), 16u64) } else { (format!("matrix {} of the {} x {} product", ["A", "B", "C"][(k - 1) % 3], SIZES[(k - 1) / 3], SIZES[(k - 1) / 3]), (SIZES[(k - 1) / 3] as u64 * SIZES[(k - 1) / 3] as u64 * 4).div_ceil(4096)) };
        let place = take(4096 * pages as usize).ok_or(format!("step {n}: no room in VO's memory on the card for {what}"))?;
        if k == 0 {
            window.write(&mut io, place, &vec![0u8; 4096 * pages as usize]).map_err(|e| format!("step {n}: {what}: {e}"))?;
        }
        tables.map(&mut take, next_va, place, pages, false).map_err(|e| format!("step {n}: mapping {what}: {e}"))?;
        placed.push((place, next_va));
        next_va += 4096 * pages;
    }
    if next_va > vaspace::SPLIT_VAS_SERVER_RM_MANAGED_VA_START {
        return Err(format!("step {n}: the matrices would reach {next_va:#x}, into the range the firmware manages"));
    }
    let (commands_at, commands_va) = placed[0];
    // The completion marks: 16 bytes for each launch (one word is written, or four when the
    // card's own time is asked for), zeroed.
    const MARK_PAGES: u64 = 160;
    let marks_at = take(4096 * MARK_PAGES as usize).ok_or(format!("step {n}: no room in VO's memory on the card for the marks"))?;
    window.write(&mut io, marks_at, &vec![0u8; 4096 * MARK_PAGES as usize]).map_err(|e| format!("step {n}: the marks: {e}"))?;
    tables.map(&mut take, next_va, marks_at, MARK_PAGES, false).map_err(|e| format!("step {n}: mapping the marks: {e}"))?;
    let marks_va = next_va;
    next_va += 4096 * MARK_PAGES;
    // `vi0os card boot --yes --tickets`: the first run of the owner's "Disguised Bits". Its data:
    // W as bags (the 4-bit layout needs 128 MiB for 65536 x 4096 weights), the same W as plain
    // 32-bit floats (1 GiB, decoded on the card only to have the product to beat on the very
    // same matrix), x, y, and the table of the lookup way.
    let tickets = proper || bench || std::env::args().any(|a| a == "--tickets");
    const T_M: u32 = 65536; // rows: the size of a language model's output layer
    const T_N: u32 = 4096; // columns
    let mut t_placed: Vec<(u64, u64)> = Vec::new();
    if tickets {
        for (what, bytes) in [("the bags", 128u64 << 20), ("the plain weights", 4 * T_M as u64 * T_N as u64), ("x", 4 * T_N as u64), ("y", 8 * 4 * T_M as u64), ("the table", 4 * 16 * T_N as u64)] {
            let pages = bytes.div_ceil(4096);
            let place = take(4096 * pages as usize).ok_or(format!("step {n}: no room in VO's memory on the card for {what}"))?;
            tables.map(&mut take, next_va, place, pages, false).map_err(|e| format!("step {n}: mapping {what}: {e}"))?;
            t_placed.push((place, next_va));
            next_va += 4096 * pages;
        }
        if bench {
            for what in ["the benchmark's X", "the benchmark's plain W", "the benchmark's C 0", "the benchmark's C 1", "the benchmark's C 2", "the benchmark's C 3"] {
                let pages = (4u64 * 4096 * 4096).div_ceil(4096);
                let place = take(4096 * pages as usize).ok_or(format!("step {n}: no room in VO's memory on the card for {what}"))?;
                tables.map(&mut take, next_va, place, pages, false).map_err(|e| format!("step {n}: mapping {what}: {e}"))?;
                t_placed.push((place, next_va));
                next_va += 4096 * pages;
            }
        }
        if next_va > vaspace::SPLIT_VAS_SERVER_RM_MANAGED_VA_START {
            return Err(format!("step {n}: the ticket run's data would reach {next_va:#x}, into the range the firmware manages"));
        }
    }
    // The full benchmark's regions: the bags, and for each size X, the plain W and four results.
    const FULL_SIZES: [u32; 2] = [4096, 8192];
    let mut f_placed: Vec<(u64, u64)> = Vec::new();
    if full || steady || stable || fed || lightning || decode || lossless_fix {
        let mut wanted: Vec<(String, u64)> = vec![("the full benchmark's bags".to_string(), 128u64 << 20)];
        for d in FULL_SIZES {
            for what in ["X", "plain W", "C 0", "C 1", "C 2", "C 3"] {
                wanted.push((format!("the full benchmark's {what} of {d}"), 4 * d as u64 * d as u64));
            }
        }
        for (what, bytes) in wanted {
            let pages = bytes.div_ceil(4096);
            let place = take(4096 * pages as usize).ok_or(format!("step {n}: no room in VO's memory on the card for {what}"))?;
            tables.map(&mut take, next_va, place, pages, false).map_err(|e| format!("step {n}: mapping {what}: {e}"))?;
            f_placed.push((place, next_va));
            next_va += 4096 * pages;
        }
        if next_va > vaspace::SPLIT_VAS_SERVER_RM_MANAGED_VA_START {
            return Err(format!("step {n}: the full benchmark's data would reach {next_va:#x}, into the range the firmware manages"));
        }
    }
    let mut p_placed: Vec<(u64, u64)> = Vec::new();
    if peak {
        for r in 0..4 {
            let pages = (64u64 << 20) / 4096;
            let place = take(4096 * pages as usize).ok_or(format!("step {n}: no room in VO's memory on the card for the peak run's result {r}"))?;
            tables.map(&mut take, next_va, place, pages, false).map_err(|e| format!("step {n}: mapping the peak run's result {r}: {e}"))?;
            p_placed.push((place, next_va));
            next_va += 4096 * pages;
        }
    }
    let slot: u64 = if fed || decode || light || sniper || scout { 0x4000 } else if tickets || full || steady || stable || lightning { 0x2800 } else { 0x800 };
    let wrote = put_tables(&mut window, &mut io, &mut written, tables.writes()).map_err(|e| format!("step {n}: {e}"))?;
    let (reads, still_busy) = flush_translations(&mut io, tables.root);
    log.say(&format!("  {} regions at {base_va:#x}..{next_va:#x} in the card's memory from {code:#x}; {} page table(s) written, translation cache flushed after {reads} read(s){}", regions.len() + placed.len(), wrote.len(), if still_busy { " (STILL BUSY after 2 s)" } else { "" }));

    // The arrays: a[i] = 0xa0000000 + i, b[i] = i * 0x10000, so a[i] + b[i] = 0xa0000000 + i * 0x10001.
    const COUNT: u32 = 256;
    const BLOCK: u32 = 64;
    let a_bytes: Vec<u8> = (0..COUNT).flat_map(|i| (0xA000_0000u32 + i).to_le_bytes()).collect();
    let b_bytes: Vec<u8> = (0..COUNT).flat_map(|i| (i * 0x1_0000).to_le_bytes()).collect();
    window.write(&mut io, array_a, &a_bytes).map_err(|e| format!("step {n}: array a: {e}"))?;
    window.write(&mut io, array_b, &b_bytes).map_err(|e| format!("step {n}: array b: {e}"))?;

    // The floating-point data and what the processor gets for it, as bit patterns.
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect() };
    const ALPHA: f32 = 1.5;
    let xs: Vec<f32> = (0..COUNT).map(|i| i as f32 * 0.37 - 11.0).collect();
    let ys: Vec<f32> = (0..COUNT).map(|i| 1.25 + i as f32 * 0.013).collect();
    let scale_add_expected: Vec<u32> = xs.iter().zip(&ys).map(|(x, y)| ALPHA.mul_add(*x, *y).to_bits()).collect();
    let product = |a: &[f32], b: &[f32], m: usize, k: usize, cols: usize| -> Vec<u32> {
        let mut c = Vec::with_capacity(m * cols);
        for row in 0..m {
            for col in 0..cols {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc = a[row * k + j].mul_add(b[j * cols + col], acc);
                }
                c.push(acc.to_bits());
            }
        }
        c
    };
    let small_a: Vec<f32> = (0..12).map(|i| i as f32 * 0.37 - 1.1).collect();
    let small_b: Vec<f32> = (0..24).map(|i| i as f32 * 0.21 + 0.3).collect();
    let small_expected = product(&small_a, &small_b, 4, 3, 8);
    const BIG: usize = 64;
    let big_a: Vec<f32> = (0..BIG * BIG).map(|i| (i % 97) as f32 * 0.013 - 0.5).collect();
    let big_b: Vec<f32> = (0..BIG * BIG).map(|i| (i % 89) as f32 * 0.017 - 0.6).collect();
    let big_expected = product(&big_a, &big_b, BIG, BIG, BIG);
    for (what, at, data) in [("array x", x_at, &xs), ("array y", y_at, &ys), ("matrix A (4x3)", sa_at, &small_a), ("matrix B (3x8)", sb_at, &small_b), ("matrix A (64x64)", ba_at, &big_a), ("matrix B (64x64)", bb_at, &big_b)] {
        window.write(&mut io, at, &floats(data)).map_err(|e| format!("step {n}: {what}: {e}"))?;
    }

    // A kernel from instructions and their kinds, scheduled by the serial rule.
    use vi0_arch::sm70sched::Kind;
    let scheduled = |lines: &[(sm70::Inst, Kind)]| -> R<Vec<u32>> {
        let kinds: Vec<Kind> = lines.iter().map(|l| l.1).collect();
        let mut words = Vec::new();
        for ((inst, _), deps) in lines.iter().zip(sm70sched::serial(&kinds)) {
            let mut inst = *inst;
            sm70sched::apply(&mut inst, &deps).map_err(|e| format!("step {n}: scheduling: {e}"))?;
            words.extend_from_slice(&inst);
        }
        Ok(words)
    };
    let e = |e: sm70::Error| format!("step {n}: the kernel: {e}");
    let o = |e: sm70ops::Error| format!("step {n}: the kernel: {e}");
    let k = |e: kernels::Error| format!("step {n}: the kernel: {e}");
    let address = |lo: u8, va: u64| -> R<[(sm70::Inst, Kind); 2]> { Ok([(sm70::mov_imm(lo, va as u32).map_err(e)?, Kind::Fixed), (sm70::mov_imm(lo + 1, (va >> 32) as u32).map_err(e)?, Kind::Fixed)]) };
    let store = |lo: u8, data: u8, offset: i32| -> R<[(sm70::Inst, Kind); 2]> { Ok([(sm70::nop(), Kind::Nop), (sm70::store_global_32(lo, data, offset).map_err(e)?, Kind::Store)]) };

    struct Try {
        what: &'static str,
        program: Vec<u32>,
        registers: u32,
        grid: [u32; 3],
        block: [u32; 3],
        expects: Vec<(u64, u32)>, // word offsets in the result page and their values
        arrays: bool,
        floats: Option<(u64, Vec<u32>)>, // where the result lies in the card's memory, and its words as the processor computes them
        timed: Option<u64>, // a speed measurement: the floating-point operations the launch does in all
        poison: Vec<u64>, // words of the card's memory the host overwrites with 0xdeadbeef before the launch, so an older right result cannot pass for this one
        check: Option<Check>, // a check of the card's memory after the launch: (right, what was seen)
        shared: u32, // shared memory a thread block needs, in bytes
        sustain: Option<f64>, // keep the card fed with this Try's kernels, in turn, until this many seconds of the card's clock have passed since the first launch ended
        barriers: u8, // block barriers the kernel uses (the launch descriptor's count)
        rezero: Vec<u64>, // with `sustain`: for each of the Try's kernels in turn, a word the host sets to 0 when a launch of that kernel has ended (a work queue's counter)
        ring: Option<usize>, // with `sustain`: this many launches are kept waiting on the card, and the launches' descriptors and marks go round a ring of RING slots (for kernels of well under a millisecond, of which a run has hundreds of thousands)
        decode: Option<(u64, u64)>, // a matrix-times-vector kernel: the bytes of weights one launch loads from the card's memory, and what the same weights are as 32-bit floats
        probes: Option<[(Vec<u32>, u64); 2]>, // with `sustain`: the kernels launched first and last, each storing the 64-bit cycle counter at this place of the result page
        requires: Option<&'static str>, // run only if the Try of this name was right
        effective: Option<f64>, // for a ticket kernel: effective operations for each real one (printed beside the real figure)
        seconds: Option<f64>, // sample the chain's throughput in one-second windows after this many seconds of warm-up
        choose: Vec<Candidate>, // if not empty: launch the candidate whose named earlier launch had the best median and was right
        stamps: bool, // ask for four-word completion marks and time each kernel of the group by the card's own clock
        more: Vec<Vec<u32>>, // further kernels launched with the same doorbell (same registers, grid, block and shared memory): the time is to the last one's completion mark
    }
    type Check = Box<dyn Fn(&mut dyn FnMut(u64) -> R<u32>) -> R<(bool, String)>>;
    struct Candidate {
        measured_by: &'static str, // the `what` of the earlier launch that measured this setting
        programs: Vec<Vec<u32>>,   // the whole chain
        registers: u32,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        check: Check,
        barriers: u8,
        rezero: Vec<u64>,
    }
    let one = ([1u32, 1, 1], [1u32, 1, 1]);
    let mut tries: Vec<Try> = Vec::new();
    tries.push(Try { what: "launch 1, the store kernel of run 22 through the new launch path", program: sm70::store_program(result_va, 0x600D_C0DE).map_err(e)?, registers: sm70::REGISTER_COUNT, grid: one.0, block: one.1, expects: vec![(0, 0x600D_C0DE)], arrays: false, floats: None, timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    {
        let mut l = vec![(sm70::mov_imm(2, 0x005E_01A1).map_err(e)?, Kind::Fixed)];
        l.extend(address(0, result_va)?);
        l.extend(store(0, 2, 4)?);
        l.push((sm70::exit(), Kind::Exit));
        tries.push(Try { what: "launch 2, a store with scheduling words by the serial rule", program: scheduled(&l)?, registers: 5, grid: one.0, block: one.1, expects: vec![(4, 0x005E_01A1)], arrays: false, floats: None, timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    {
        // 5 + 7 = 12; + 0x100 = 0x10c; << 4 = 0x10c0: each result stored as it is made.
        let mut l = address(0, result_va)?.to_vec();
        l.push((sm70::mov_imm(2, 5).map_err(e)?, Kind::Fixed));
        l.push((sm70::mov_imm(3, 7).map_err(e)?, Kind::Fixed));
        l.push((sm70ops::iadd3(2, 2, 3).map_err(o)?, Kind::Fixed));
        l.extend(store(0, 2, 8)?);
        l.push((sm70ops::iadd3_imm(2, 2, 0x100).map_err(o)?, Kind::Fixed));
        l.extend(store(0, 2, 12)?);
        l.push((sm70ops::shl_imm(2, 2, 4).map_err(o)?, Kind::Fixed));
        l.extend(store(0, 2, 16)?);
        l.push((sm70::exit(), Kind::Exit));
        tries.push(Try { what: "launch 3, arithmetic: IADD3 of two registers, IADD3 with an immediate, SHL", program: scheduled(&l)?, registers: 6, grid: one.0, block: one.1, expects: vec![(8, 12), (12, 0x10C), (16, 0x10C0)], arrays: false, floats: None, timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    {
        // a[5] loaded and stored in the result page.
        let mut l = address(0, result_va)?.to_vec();
        l.extend(address(2, a_va)?);
        l.push((sm70ops::load_global_32(4, 2, 20).map_err(o)?, Kind::Load));
        l.extend(store(0, 4, 20)?);
        l.push((sm70::exit(), Kind::Exit));
        tries.push(Try { what: "launch 4, a load: a[5] read from memory and stored", program: scheduled(&l)?, registers: 7, grid: one.0, block: one.1, expects: vec![(20, 0xA000_0005)], arrays: false, floats: None, timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    {
        let kernel = kernels::loop_sum(100, result_va + 24).map_err(k)?;
        tries.push(Try { what: "launch 5, a loop: the sum of 1..100 (ISETP, BRA)", program: kernel.words, registers: kernel.registers, grid: one.0, block: one.1, expects: vec![(24, 5050)], arrays: false, floats: None, timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    {
        let kernel = kernels::add_arrays(a_va, b_va, out_va, COUNT, BLOCK).map_err(k)?;
        let (grid, block) = kernels::grid_for(COUNT, BLOCK).map_err(k)?;
        tries.push(Try { what: "launch 6, out[i] = a[i] + b[i] by 256 threads in 4 blocks (S2R, the grid)", program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: true, floats: None, timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    let f = |e: fpkernels::Error| format!("step {n}: the kernel: {e}");
    {
        let kernel = fpkernels::scale_add(x_va, y_va, f_va, ALPHA, COUNT, BLOCK).map_err(f)?;
        let (grid, block) = kernels::grid_for(COUNT, BLOCK).map_err(k)?;
        tries.push(Try { what: "launch 7, floats: out[i] = 1.5 * x[i] + y[i] by 256 threads (FFMA)", program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: Some((f_at, scale_add_expected)), timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    {
        let kernel = fpkernels::matmul(&fpkernels::Matrices { a: sa_va, b: sb_va, c: sc_va, m: 4, k: 3, n: 8 }, [8, 4]).map_err(f)?;
        let (grid, block) = fpkernels::grid_for_matrix(4, 8, [8, 4]).map_err(f)?;
        tries.push(Try { what: "launch 8, a matrix product: 4x3 times 3x8, one thread an element (IMAD, the y index, the loop)", program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: Some((sc_at, small_expected)), timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    {
        let kernel = fpkernels::matmul(&fpkernels::Matrices { a: ba_va, b: bb_va, c: bc_va, m: BIG as u32, k: BIG as u32, n: BIG as u32 }, [16, 16]).map_err(f)?;
        let (grid, block) = fpkernels::grid_for_matrix(BIG as u32, BIG as u32, [16, 16]).map_err(f)?;
        tries.push(Try { what: "launch 9, a matrix product: 64x64 times 64x64, 4096 threads in 16 blocks", program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: Some((bc_at, big_expected)), timed: None, poison: Vec::new(), check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
    }
    // THE BASELINE of the owner's "Disguised Bits" plan: the matrix product C = A * B in 32-bit
    // floats on matrices big enough to time, 1024, 2048 and 4096 square. The host can write
    // the card's memory only a word at a time, so the card fills A and B itself by a rule
    // the host can repeat (vi0_arch::fpfill), and the host checks 64 elements of each C against
    // the same sums done on the processor in the kernel's own order (vi0_arch::fpmatmul::element).
    // Run 26 measured the scheduling on a loop that touches no memory: NAK's real scheduling was
    // right in all its launches (11 to 14 teraflops), the serial rule with a small delay was
    // twice as fast on one chain and wrong on eight. The real scheduling is tried with 1, 2 and 4
    // accumulators a thread; a wrong sample marks the launch as no measurement.
    use fpbench::Sched;
    let rule_a = fpfill::Rule { first: 0x3F00_0000, step: 4, wrap: 1 << 20 }; // 0.5 upwards, below 0.75
    let rule_b = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 }; // 0.25 upwards, below 0.375
    fpfill::check_rule(&rule_a).and(fpfill::check_rule(&rule_b)).map_err(|e| format!("step {n}: the fill rule: {e}"))?;
    // Run 27: the serial rule with a delay of 4 raised an MMU fault in the 1024 product (Xid 31:
    // a load or store at an address read too early), which stopped the channel and the run.
    // With run 26's wrong result that is twice: the serial rule is used only with delay 15.
    let tunings: [(&str, Sched, u8); 4] = [
        ("NAK's real scheduling, 1 accumulator", Sched::Timed, 1),
        ("NAK's real scheduling, 2 accumulators", Sched::Timed, 2),
        ("NAK's real scheduling, 4 accumulators", Sched::Timed, 4),
        ("serial rule, delay 15, 1 accumulator", Sched::Serial { delay: 15 }, 1),
    ];
    let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
    // `vi0os card boot --yes --scheduling` leaves the baseline out and runs the scheduling study below instead.
    let study = std::env::args().any(|a| a == "--scheduling");
    for (si, size) in SIZES.into_iter().enumerate().filter(|_| !study && !tickets && !full && !peak && !steady && !stable && !fed && !lightning && !decode && !queue_probe) {
        let [(a_at, a_va), (b_at, b_va), (c_at, c_va)] = [placed[1 + 3 * si], placed[2 + 3 * si], placed[3 + 3 * si]];
        let elements = size as u64 * size as u64;
        for (letter, at, va, rule) in [("A", a_at, a_va, rule_a), ("B", b_at, b_va, rule_b)] {
            for (first, count) in fpfill::runs(elements, &rule) {
                let kernel = fpfill::fill(va + 4 * first, count, &rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| format!("step {n}: filling {letter} of {size}: {e}"))?;
                let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| format!("step {n}: filling {letter} of {size}: {e}"))?;
                let probes = [first, first + 1, first + count as u64 / 2 + 1, first + count as u64 - 1];
                let check: Check = Box::new(move |read| {
                    let mut bad = Vec::new();
                    for e in probes {
                        let got = read(at + 4 * e)?;
                        if got != fpfill::value(&rule, e) {
                            bad.push(format!("element {e} reads {got:#010x}, the rule says {:#010x}", fpfill::value(&rule, e)));
                        }
                    }
                    Ok((bad.is_empty(), if bad.is_empty() { format!("{} elements read back follow the rule", probes.len()) } else { bad.join("; ") }))
                });
                tries.push(Try { what: name(format!("fill {letter} of the {size} x {size} product, elements {first}..{}", first + count as u64)), program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            }
        }
        // The 64 elements of C the host checks: the four corners and 60 spread by a fixed rule.
        let mut places: Vec<(u32, u32)> = vec![(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)];
        let mut seed = 0x9E37_79B9u32 ^ size;
        while places.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push(((seed >> 8) % size, (seed >> 20) % size));
        }
        let mx = fpkernels::Matrices { a: a_va, b: b_va, c: c_va, m: size, k: size, n: size };
        for (label, sched, accumulators) in tunings {
            let what = name(format!("matrix product {size} x {size}, {label}"));
            let kernel = fpmatmul::build(&mx, [16, 16], &fpmatmul::Tuning { sched, accumulators }).map_err(|e| format!("step {n}: {what}: {e}"))?;
            let (grid, block) = fpkernels::grid_for_matrix(size, size, [16, 16]).map_err(|e| format!("step {n}: {what}: {e}"))?;
            let expected: Vec<(u64, u32, u32, u32)> = places.iter().map(|&(row, col)| {
                let value = fpmatmul::element(&|i| f32::from_bits(fpfill::value(&rule_a, i)), &|i| f32::from_bits(fpfill::value(&rule_b, i)), size, size, row, col, accumulators, &|x, y, z| x.mul_add(y, z));
                (c_at + 4 * (row as u64 * size as u64 + col as u64), value.to_bits(), row, col)
            }).collect();
            let poison: Vec<u64> = expected.iter().map(|e| e.0).collect();
            let check: Check = Box::new(move |read| {
                let mut bad = Vec::new();
                for &(at, bits, row, col) in &expected {
                    let got = read(at)?;
                    if got != bits {
                        bad.push(format!("C[{row}][{col}] reads {got:#010x} = {:e}, the processor gets {bits:#010x} = {:e}", f32::from_bits(got), f32::from_bits(bits)));
                    }
                }
                let first = &expected[expected.len() - 1];
                Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 elements of C checked are bit for bit the processor's (the last one, C[{}][{}], is {:e})", first.2, first.3, f32::from_bits(first.1)) } else { format!("{} of 64 elements of C checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
            });
            tries.push(Try { what, program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(fpmatmul::operations(&mx)), poison, check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
    }

    // THE SCHEDULING STUDY (only with --scheduling). Run 26, the multiply-add loop on registers,
    // one chain, 65536 threads: the serial rule with delay 4 gave "22.6 teraflops and the right
    // result"; NAK's real scheduling gave 11.0. Run 29 showed that check was too weak to carry
    // those numbers: every thread stored its result at the SAME word, so the host saw only the
    // last writer. Under the serial rule with delay 4 one launch read 60 teraflops (more than
    // the card can do) with that word right, and another left a word that only a few rounds of
    // the loop give: threads were leaving the loop early and the check could not see it.
    // So here every thread stores its result at a word of its own (out[i], i = the thread's
    // number), the host overwrites the words it will read before each launch, and reads them
    // all back (every 16th of a million): a launch counts only if every thread it read did
    // all its rounds. The same kernel every time; only the scheduling words, or the number
    // and grouping of threads, change. The launches that may compute wrongly are last.
    if study {
        use vi0_arch::sm70sched::Deps;
        let mul = 0.999_999f32;
        let add = 0.5f32;
        let rounds = 1_000_000u32;
        const PER_ROUND: u32 = 16;
        let mut end = 1.0f32;
        for _ in 0..rounds as u64 * PER_ROUND as u64 {
            end = end.mul_add(mul, add);
        }
        let end = end.to_bits();
        // The threads' results go to the 64 MiB that the baseline uses for A of the 4096 product.
        let (out_at, out_va) = placed[7];
        let fe = |e: sm70fp::Error| format!("step {n}: the study's kernel: {e}");
        let build = |block_x: u32| -> R<Vec<sm70::Inst>> {
            let mut l: Vec<sm70::Inst> = vec![
                sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(o)?,
                sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(o)?,
                sm70fp::imad_imm(10, 10, block_x, 11).map_err(fe)?, // i = block * threads a block + thread
                sm70ops::shl_imm(10, 10, 2).map_err(o)?,            // 4 * i
                sm70::mov_imm(0, 0).map_err(e)?,
                sm70::mov_imm(6, 1.0f32.to_bits()).map_err(e)?,
                sm70::mov_imm(7, mul.to_bits()).map_err(e)?,
                sm70::mov_imm(8, add.to_bits()).map_err(e)?,
            ];
            for _ in 0..PER_ROUND {
                l.push(sm70fp::ffma(6, 6, 7, 8).map_err(fe)?);
            }
            l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(o)?);
            l.push(sm70ops::isetp_imm(0, sm70ops::Cmp::Lt, false, 0, rounds).map_err(o)?);
            l.push(sm70ops::bra(-16 * (PER_ROUND as i32 + 3), Some((0, false))).map_err(o)?);
            l.push(sm70::mov_imm(2, out_va as u32).map_err(e)?);
            l.push(sm70ops::iadd3(2, 2, 10).map_err(o)?);
            l.push(sm70::mov_imm(3, (out_va >> 32) as u32).map_err(e)?);
            l.push(sm70::nop());
            l.push(sm70::store_global_32(2, 6, 0).map_err(e)?);
            l.push(sm70::exit());
            Ok(l)
        };
        #[derive(Clone, Copy)]
        enum Rule { Timed, Serial(u8) }
        let schedule = |code: &[sm70::Inst], rule: Rule| -> R<Vec<Deps>> {
            match rule {
                Rule::Timed => sm70timed::schedule(code).map_err(|e| format!("step {n}: the study's scheduling: {e}")),
                Rule::Serial(delay) => {
                    let kinds: Vec<Kind> = code.iter().map(|i| sm70fp::kind_of(i).ok_or(format!("step {n}: the study's kernel has an instruction with no scheduling kind"))).collect::<R<Vec<Kind>>>()?;
                    Ok(sm70sched::serial(&kinds).into_iter().map(|mut d| { d.delay = delay; d }).collect())
                }
            }
        };
        type Tweak = Box<dyn Fn(&mut Vec<Deps>)>;
        let none = || -> Tweak { Box::new(|_| {}) };
        let timed_delays: Vec<u8> = schedule(&build(1024)?, Rule::Timed)?.iter().map(|d| d.delay).collect();
        // (name, the rule, what is then changed in the scheduling words, blocks, threads a block)
        let variants: Vec<(&'static str, Rule, Tweak, u32, u32)> = vec![
            ("study 1: NAK's real scheduling", Rule::Timed, none(), 64, 1024),
            ("study 2: serial rule, delay 15", Rule::Serial(15), none(), 64, 1024),
            ("study 3: NAK's real scheduling, the yield bit set on every instruction", Rule::Timed, Box::new(|d| d.iter_mut().for_each(|x| x.yld = true)), 64, 1024),
            ("study 4: the serial rule's barriers with the real scheduling's delays", Rule::Serial(15), { let t = timed_delays.clone(); Box::new(move |d| d.iter_mut().zip(&t).for_each(|(x, delay)| x.delay = *delay)) }, 64, 1024),
            ("study 5: NAK's real scheduling, 65536 threads as 256 blocks of 256", Rule::Timed, none(), 256, 256),
            ("study 6: NAK's real scheduling, 16384 threads (16 blocks of 1024)", Rule::Timed, none(), 16, 1024),
            ("study 7: NAK's real scheduling, 1048576 threads (1024 blocks of 1024)", Rule::Timed, none(), 1024, 1024),
            ("study 8: NAK's real scheduling, 1048576 threads as 4096 blocks of 256", Rule::Timed, none(), 4096, 256),
            ("study 9: serial rule, delay 12", Rule::Serial(12), none(), 64, 1024),
            ("study 10: serial rule, delay 8", Rule::Serial(8), none(), 64, 1024),
            ("study 11: serial rule, delay 4", Rule::Serial(4), none(), 64, 1024),
            ("study 12: serial rule, delay 4, the yield bit set on every instruction", Rule::Serial(4), Box::new(|d| d.iter_mut().for_each(|x| x.yld = true)), 64, 1024),
            ("study 13: serial rule, delay 4, 65536 threads as 256 blocks of 256", Rule::Serial(4), none(), 256, 256),
            ("study 14: serial rule, delay 4, 16384 threads (16 blocks of 1024)", Rule::Serial(4), none(), 16, 1024),
            ("study 15: NAK's real scheduling with every delay above 4 cut to 4", Rule::Timed, Box::new(|d| d.iter_mut().for_each(|x| x.delay = x.delay.min(4))), 64, 1024),
            ("study 16: NAK's real scheduling with every delay set to 1", Rule::Timed, Box::new(|d| d.iter_mut().for_each(|x| x.delay = 1)), 64, 1024),
        ];
        for (what, rule, tweak, blocks, block_x) in variants {
            let mut code = build(block_x)?;
            let mut deps = schedule(&code, rule)?;
            tweak(&mut deps);
            let mut words = Vec::with_capacity(code.len() * 4);
            for (inst, d) in code.iter_mut().zip(&deps) {
                sm70sched::apply(inst, d).map_err(|e| format!("step {n}: {what}: {e}"))?;
                words.extend_from_slice(inst);
            }
            let threads = blocks as u64 * block_x as u64;
            // Every thread up to 65536; of more, every 16th and the last.
            let step = if threads > 65536 { 16 } else { 1 };
            let mut read: Vec<u64> = (0..threads).step_by(step).collect();
            if read.last() != Some(&(threads - 1)) {
                read.push(threads - 1);
            }
            let poison: Vec<u64> = read.iter().map(|i| out_at + 4 * i).collect();
            let check: Check = Box::new(move |reader| {
                let mut wrong: Vec<(u64, u32)> = Vec::new();
                let mut untouched = 0usize;
                for i in &read {
                    let got = reader(out_at + 4 * i)?;
                    if got != end {
                        if got == 0xDEAD_BEEF {
                            untouched += 1;
                        }
                        wrong.push((*i, got));
                    }
                }
                let text = if wrong.is_empty() {
                    format!("all {} threads read ({} launched) did all their rounds", read.len(), threads)
                } else {
                    format!("{} of {} threads read ({} launched) did NOT end with the right number ({} of them stored nothing); the first: {}", wrong.len(), read.len(), threads, untouched, wrong.iter().take(4).map(|(i, w)| format!("thread {i} stored {w:#010x} = {:e}", f32::from_bits(*w))).collect::<Vec<_>>().join(", "))
                };
                Ok((wrong.is_empty(), text))
            });
            tries.push(Try { what, program: words, registers: 14, grid: [blocks, 1, 1], block: [block_x, 1, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(threads * rounds as u64 * PER_ROUND as u64 * 2), poison, check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
    }

    // DISGUISED BITS, the first run (only with --tickets). The owner's idea: W does not travel as
    // 32-bit floats but as tickets of 2 or 4 bits (indices into a codebook), packed in 128-bit
    // bags of one fixed layout; a kernel loads a bag and swaps each ticket for its value in
    // registers, right before the multiply. The product is y = W * x, 65536 rows of 4096
    // weights, one thread a row, every thread storing at a word of its own. The ways compared:
    // the plain float product; 4a, the codebook in each block's shared memory; 4b, four codebook
    // values in registers chosen by selects (2-bit tickets); 4c, a table of x[j] times every
    // codebook value, the product then only lookups and adds. Every way is scheduled by the
    // serial rule with delay 15 (run 30: right). None of sm70bits's instructions has run on the
    // card, so five small launches try them one at a time first: a wrong encoding stops the
    // channel, and then the log says which instruction it was.
    if tickets && !proper && !bench {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::sm70bits::{self, Class, Logic};
        use vi0_arch::ticketbase::{self, Product, WordRule};
        use vi0_arch::{ticketlut, ticketmv};
        let kind_of = |inst: &sm70::Inst| -> R<Kind> {
            match sm70bits::class(inst) {
                Some(Class::Load) => Ok(Kind::Load),
                Some(Class::Store) => Ok(Kind::Store),
                Some(_) => Ok(Kind::Fixed),
                None => sm70fp::kind_of(inst).ok_or(format!("step {n}: a probe has an instruction with no scheduling kind")),
            }
        };
        let probe = |insts: Vec<sm70::Inst>| -> R<Vec<u32>> {
            let mut lines = Vec::with_capacity(insts.len());
            for inst in insts {
                lines.push((inst, kind_of(&inst)?));
            }
            scheduled(&lines)
        };
        let bt = |e: sm70bits::Error| format!("step {n}: a probe: {e}");
        let fe = |e: sm70fp::Error| format!("step {n}: a probe: {e}");
        // A probe's results go to the result page from word 32 on.
        let at = |w: u64| 0x80 + 4 * w;
        let stores = |pairs: &[(u8, u64)]| -> R<Vec<sm70::Inst>> {
            let mut v = Vec::new();
            for (reg, w) in pairs {
                v.push(sm70::nop());
                v.push(sm70::store_global_32(0, *reg, at(*w) as i32).map_err(e)?);
            }
            Ok(v)
        };
        let result_address = || -> R<Vec<sm70::Inst>> { Ok(vec![sm70::mov_imm(0, result_va as u32).map_err(e)?, sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?]) };
        let mut probes: Vec<(&'static str, Vec<sm70::Inst>, Vec<(u64, u32)>, u32, u32)> = Vec::new(); // name, code, expected words, highest register, shared bytes
        {
            // a[0..4] = 0xa0000000.. were written by the host above.
            let mut c = result_address()?;
            c.push(sm70::mov_imm(2, a_va as u32).map_err(e)?);
            c.push(sm70::mov_imm(3, (a_va >> 32) as u32).map_err(e)?);
            c.push(sm70bits::load_global(4, 2, 0, 4).map_err(bt)?);
            c.extend(stores(&[(4, 0), (5, 1), (6, 2), (7, 3)])?);
            c.push(sm70::exit());
            probes.push(("probe 1, a 128-bit load: four words of a into four registers", c, vec![(at(0), 0xA000_0000), (at(1), 0xA000_0001), (at(2), 0xA000_0002), (at(3), 0xA000_0003)], 7, 0));
        }
        {
            let mut c = result_address()?;
            c.push(sm70::mov_imm(2, 0xDEAD_BEEF).map_err(e)?);
            c.push(sm70bits::shr_imm(3, 2, 4, false).map_err(bt)?);
            c.push(sm70bits::lop_imm(4, 2, 0x0000_0FF0, Logic::And).map_err(bt)?);
            c.push(sm70bits::lop_imm(5, 2, 0x0000_0FF0, Logic::Or).map_err(bt)?);
            c.push(sm70bits::lop_imm(6, 2, 0x0000_0FF0, Logic::Xor).map_err(bt)?);
            c.push(sm70::nop());
            c.extend(stores(&[(3, 4), (4, 5), (5, 6), (6, 7)])?);
            c.push(sm70::exit());
            probes.push(("probe 2, a right shift and AND, OR, XOR with an immediate", c, vec![(at(4), 0xDEAD_BEEF >> 4), (at(5), 0xDEAD_BEEF & 0xFF0), (at(6), 0xDEAD_BEEF | 0xFF0), (at(7), 0xDEAD_BEEF ^ 0xFF0)], 6, 0));
        }
        {
            let mut c = result_address()?;
            c.push(sm70::mov_imm(2, 0x0051_A2ED).map_err(e)?);
            c.push(sm70::nop());
            c.push(sm70bits::store_shared_32(None, 2, 8).map_err(bt)?);
            c.push(sm70::mov_imm(5, 8).map_err(e)?);
            c.push(sm70bits::load_shared_32(3, None, 8).map_err(bt)?);
            c.push(sm70bits::load_shared_32(4, Some(5), 0).map_err(bt)?);
            c.extend(stores(&[(3, 8), (4, 9)])?);
            c.push(sm70::exit());
            probes.push(("probe 3, shared memory: a store, then a load by offset and a load by register", c, vec![(at(8), 0x0051_A2ED), (at(9), 0x0051_A2ED)], 5, 64));
        }
        {
            let mut c = result_address()?;
            c.push(sm70::mov_imm(2, 1).map_err(e)?);
            c.push(sm70::mov_imm(3, 0xAAAA).map_err(e)?);
            c.push(sm70::mov_imm(4, 0xBBBB).map_err(e)?);
            c.push(sm70ops::isetp_imm(0, sm70ops::Cmp::Ne, false, 2, 0).map_err(o)?);
            c.push(sm70bits::sel(5, 0, false, 3, 4).map_err(bt)?);
            c.push(sm70bits::sel(6, 0, true, 3, 4).map_err(bt)?);
            c.extend(stores(&[(5, 10), (6, 11)])?);
            c.push(sm70::exit());
            probes.push(("probe 4, a select: by a true predicate and by its negation", c, vec![(at(10), 0xAAAA), (at(11), 0xBBBB)], 6, 0));
        }
        {
            let mut c = result_address()?;
            c.push(sm70::mov_imm(2, 1.5f32.to_bits()).map_err(e)?);
            c.push(sm70::mov_imm(3, 2.5f32.to_bits()).map_err(e)?);
            c.push(sm70fp::fmul(4, 2, 3).map_err(fe)?);
            c.extend(stores(&[(4, 12)])?);
            c.push(sm70::exit());
            probes.push(("probe 5, a float multiply: 1.5 * 2.5", c, vec![(at(12), 3.75f32.to_bits())], 4, 0));
        }
        for (what, insts, expects, highest, shared) in probes {
            tries.push(Try { what, program: probe(insts)?, registers: highest + 1 + sm70::RESERVED_GPRS, grid: one.0, block: one.1, expects, arrays: false, floats: None, timed: None, poison: Vec::new(), check: None, shared, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }

        // The data and the products.
        let [(bags_at, bags_va), (plain_at, plain_va), (x_at, x_va), (y_at, y_va), (table_at, table_va)] = [t_placed[0], t_placed[1], t_placed[2], t_placed[3], t_placed[4]];
        const BLOCK_X: u32 = 256;
        const ACC: u8 = 4;
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let x_rule = fpfill::Rule { first: 0x3F00_0000, step: 4, wrap: 1 << 20 };
        let xs: Vec<f32> = (0..T_N as u64).map(|j| f32::from_bits(fpfill::value(&x_rule, j))).collect();
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        // x, by the fill of the baseline.
        {
            let kernel = fpfill::fill(x_va, T_N, &x_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling x", e.to_string()))?;
            let (grid, block) = fpfill::grid_for_fill(T_N, 1024).map_err(|e| te("filling x", e.to_string()))?;
            let probes = [0u64, 1, T_N as u64 / 2, T_N as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&x_rule, *e) => None, Ok(got) => Some(format!("x[{e}] reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(Try { what: "tickets: x filled on the card (4096 floats)", program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
        // The bags: 128 MiB of words by the word rule. Read as 4-bit bags they are the whole
        // 65536 x 4096 matrix; read as 2-bit bags, their first half is.
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}, the rule says {:#010x}", ticketbase::word(&words, *e))), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(Try { what: "tickets: the bags made on the card (128 MiB of words by a rule)", program: built.kernel.words, registers: built.kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
        // The rows the host checks: every 16th and the last.
        let mut rows: Vec<u32> = (0..T_M).step_by(16).collect();
        rows.push(T_M - 1);
        let y_poison: Vec<u64> = rows.iter().map(|r| y_at + 4 * *r as u64).collect();
        let y_check = |expected: Vec<u32>, rows: Vec<u32>| -> Check {
            Box::new(move |read| {
                let mut bad = Vec::new();
                let mut untouched = 0;
                for (row, bits) in rows.iter().zip(&expected) {
                    let got = read(y_at + 4 * *row as u64)?;
                    if got != *bits {
                        if got == 0xDEAD_BEEF {
                            untouched += 1;
                        }
                        bad.push(format!("y[{row}] reads {got:#010x} = {:e}, the processor gets {bits:#010x} = {:e}", f32::from_bits(got), f32::from_bits(*bits)));
                    }
                }
                Ok((bad.is_empty(), if bad.is_empty() { format!("{} of {} rows checked are bit for bit the processor's (y[0] = {:e})", rows.len(), rows.len(), f32::from_bits(expected[0])) } else { format!("{} of {} rows checked are wrong ({untouched} stored nothing): {}", bad.len(), rows.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
            })
        };
        let operations = 2 * T_M as u64 * T_N as u64; // counted as two operations a weight for every way, so the figures compare
        for bits in [4u8, 2] {
            let layout = Layout { ticket_bits: bits };
            let be = |e: bags::Error| format!("step {n}: the {bits}-bit bags: {e}");
            let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, T_N).map_err(be)?);
            let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
            let bag_count = T_M * (T_N / bag_weights);
            log.say(&format!("  {bits}-bit tickets: {bag_weights} weights a bag, {levels} codebook values from {:e} to {:e}; W travels as {} MiB (plain 32-bit floats: {} MiB); instructions for one bag: shared-memory way {}, select way {}, lookup way {}", codebook[0], codebook[levels as usize - 1], bags::bytes_moved(&layout, T_M, T_N).map_err(be)? >> 20, bags::bytes_plain(T_M, T_N, 32) >> 20, ticketmv::bag_instructions(&layout, ticketmv::Way::Booth), ticketmv::bag_instructions(&layout, ticketmv::Way::Pocket), ticketlut::bag_instructions(&layout)));
            // What the processor gets for the checked rows: once with fused multiply-adds (the
            // plain product and ways 4a and 4b must all give these bits), once for the lookup way.
            let row_bags = |row: u32| -> Vec<u32> { (0..row_words as u64).map(|k| ticketbase::word(&words, row as u64 * row_words as u64 + k)).collect() };
            let mut fused: Vec<u32> = Vec::with_capacity(rows.len());
            let mut looked: Vec<u32> = Vec::with_capacity(rows.len());
            for row in &rows {
                let rb = row_bags(*row);
                fused.push(bags::row_sum(&layout, &rb, T_N, &codebook, &xs, ACC, &|a, b, c| a.mul_add(b, c)).map_err(be)?.to_bits());
                looked.push(ticketlut::row_sum(&layout, &rb, T_N, &codebook, &xs, ACC, &|a, b| a * b, &|a, b| a + b).to_bits());
            }
            let product = Product { w: bags_va, x: x_va, y: y_va, m: T_M, n: T_N };
            let (grid, block) = ticketbase::grid(T_M, BLOCK_X).map_err(|e| te("the grid", e.to_string()))?;
            // The plain weights, decoded on the card from the bags, a thread a bag.
            {
                let what = name(format!("tickets, {bits}-bit: the bags decoded to plain floats on the card (the matrix to beat, 1 GiB)"));
                let built = ticketbase::decode_bags(&layout, bags_va, plain_va, bag_count, &codebook, 1024).map_err(|e| te(what, e.to_string()))?;
                let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te(what, e.to_string()))?;
                let total = T_M as u64 * T_N as u64;
                let probes = [0u64, bag_weights as u64 - 1, total / 2 + 5, total - 1];
                let (cb, w) = (codebook.clone(), words);
                let check: Check = Box::new(move |read| {
                    let mut bad = Vec::new();
                    for e in probes {
                        let (bag, position) = (e / bag_weights as u64, (e % bag_weights as u64) as u32);
                        let four = [ticketbase::word(&w, 4 * bag), ticketbase::word(&w, 4 * bag + 1), ticketbase::word(&w, 4 * bag + 2), ticketbase::word(&w, 4 * bag + 3)];
                        let expected = cb[bags::ticket(&layout, &four, position).map_err(|e| e.to_string())? as usize].to_bits();
                        let got = read(plain_at + 4 * e)?;
                        if got != expected {
                            bad.push(format!("weight {e} reads {got:#010x}, its ticket's value is {expected:#010x}"));
                        }
                    }
                    Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            }
            let timed = |what: &'static str, built: ticketbase::Built, expected: &Vec<u32>, tries: &mut Vec<Try>| {
                tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(operations), poison: y_poison.clone(), check: Some(y_check(expected.clone(), rows.clone())), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            };
            let what = name(format!("tickets, {bits}-bit matrix: THE PLAIN PRODUCT, W as 32-bit floats"));
            timed(what, ticketbase::plain(&Product { w: plain_va, ..product }, BLOCK_X, ACC).map_err(|e| te(what, e.to_string()))?, &fused, &mut tries);
            let what = name(format!("tickets, {bits}-bit: way 4a, the codebook in shared memory"));
            timed(what, ticketmv::build(&layout, ticketmv::Way::Booth, &product, &codebook, BLOCK_X, ACC).map_err(|e| te(what, e.to_string()))?, &fused, &mut tries);
            if bits == 2 {
                let what = name(format!("tickets, {bits}-bit: way 4b, four codebook values in registers, chosen by selects"));
                timed(what, ticketmv::build(&layout, ticketmv::Way::Pocket, &product, &codebook, BLOCK_X, ACC).map_err(|e| te(what, e.to_string()))?, &fused, &mut tries);
            }
            {
                let what = name(format!("tickets, {bits}-bit: way 4c, the table of x times every codebook value made on the card"));
                let built = ticketlut::make_table(&layout, x_va, table_va, T_N, &codebook, 256).map_err(|e| te(what, e.to_string()))?;
                let (g, b) = ticketbase::grid(T_N, 256).map_err(|e| te(what, e.to_string()))?;
                let probes = [(0u64, 0u64), (0, levels as u64 - 1), (T_N as u64 - 1, 0), (T_N as u64 - 1, levels as u64 - 1)];
                let (cb, xs2) = (codebook.clone(), xs.clone());
                let check: Check = Box::new(move |read| {
                    let mut bad = Vec::new();
                    for (j, v) in probes {
                        let expected = (xs2[j as usize] * cb[v as usize]).to_bits();
                        let got = read(table_at + 4 * (j * levels as u64 + v))?;
                        if got != expected {
                            bad.push(format!("entry ({j}, {v}) reads {got:#010x}, x times the value is {expected:#010x}"));
                        }
                    }
                    Ok((bad.is_empty(), if bad.is_empty() { "4 table entries read back are x times the codebook value".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: Some(2 * T_N as u64 * levels as u64), poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            }
            let what = name(format!("tickets, {bits}-bit: way 4c, the product as table lookups and adds"));
            timed(what, ticketlut::build(&layout, &product, table_va, BLOCK_X, ACC).map_err(|e| te(what, e.to_string()))?, &looked, &mut tries);
        }
    }

    // DISGUISED BITS, THE PROPER RUN (only with --proper): what each way sustains. Run 31 timed
    // each way once, on one launch of under a millisecond to a third of a second, against a
    // plain product whose threads each walk a row of their own. Here:
    //   - every way is launched as 8 kernels with one doorbell (each writing a y of its own, so
    //     each is checked), the time taken to the last one's completion mark: the launch's own
    //     cost is spread over eight products;
    //   - that is done three times for every way, and all three are reported: the first, the
    //     spread, and whether the number is stable;
    //   - the plain product and the shared-memory ticket product also run on the interleaved
    //     layout (vi0_arch::roads: the 32 threads of a warp read one unbroken 512 bytes at each
    //     step: the owner's "many roads"), on the very same matrix, so each is seen at its best;
    //   - of every product, 1025 rows (every 64th and the last) are overwritten before and
    //     compared bit for bit with the processor after.
    // The matrix is 65536 rows of 4096 weights, one thread a row in blocks of 256, 4
    // accumulators, the serial rule with delay 15. A weight counts as two operations for every
    // way, so the teraflops compare; the lookup way does one add a weight and no multiply.
    if proper {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::ticketbase::{self, Product, WordRule};
        use vi0_arch::{roads, ticketlut, ticketmv};
        const KERNELS: u64 = 8;
        const ROUNDS: u32 = 3;
        const BLOCK_X: u32 = 256;
        const ACC: u8 = 4;
        let [(bags_at, bags_va), (plain_at, plain_va), (x_at, x_va), (y_at, y_va), (table_at, table_va)] = [t_placed[0], t_placed[1], t_placed[2], t_placed[3], t_placed[4]];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let x_rule = fpfill::Rule { first: 0x3F00_0000, step: 4, wrap: 1 << 20 };
        let xs: Vec<f32> = (0..T_N as u64).map(|j| f32::from_bits(fpfill::value(&x_rule, j))).collect();
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        {
            let kernel = fpfill::fill(x_va, T_N, &x_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling x", e.to_string()))?;
            let (grid, block) = fpfill::grid_for_fill(T_N, 1024).map_err(|e| te("filling x", e.to_string()))?;
            let probes = [0u64, 1, T_N as u64 / 2, T_N as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&x_rule, *e) => None, Ok(got) => Some(format!("x[{e}] reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(Try { what: "proper: x filled on the card (4096 floats)", program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}, the rule says {:#010x}", ticketbase::word(&words, *e))), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(Try { what: "proper: the bags made on the card (128 MiB of words by a rule)", program: built.kernel.words, registers: built.kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
        let mut rows: Vec<u32> = (0..T_M).step_by(64).collect();
        rows.push(T_M - 1);
        let y_bytes = 4 * T_M as u64;
        let (grid, block) = ticketbase::grid(T_M, BLOCK_X).map_err(|e| te("the grid", e.to_string()))?;
        let operations = KERNELS * 2 * T_M as u64 * T_N as u64;
        // One way, three times: 8 kernels a doorbell, each with a y of its own, all checked.
        let sustained = |way: &str, build: &dyn Fn(u64) -> R<ticketbase::Built>, expected: &Vec<u32>, tries: &mut Vec<Try>| -> R<()> {
            let mut kernels: Vec<ticketbase::Built> = Vec::new();
            for q in 0..KERNELS {
                kernels.push(build(y_va + q * y_bytes)?);
            }
            for round in 1..=ROUNDS {
                let poison: Vec<u64> = (0..KERNELS).flat_map(|q| rows.iter().map(move |r| y_at + q * y_bytes + 4 * *r as u64)).collect();
                let (rows2, expected2) = (rows.clone(), expected.clone());
                let check: Check = Box::new(move |read| {
                    let mut bad = Vec::new();
                    let mut untouched = 0;
                    for q in 0..KERNELS {
                        for (row, bits) in rows2.iter().zip(&expected2) {
                            let got = read(y_at + q * y_bytes + 4 * *row as u64)?;
                            if got != *bits {
                                if got == 0xDEAD_BEEF {
                                    untouched += 1;
                                }
                                bad.push(format!("kernel {q}: y[{row}] reads {got:#010x}, the processor gets {bits:#010x}"));
                            }
                        }
                    }
                    let all = KERNELS as usize * rows2.len();
                    Ok((bad.is_empty(), if bad.is_empty() { format!("{all} of {all} rows checked ({} in each of {KERNELS} products) are bit for bit the processor's", rows2.len()) } else { format!("{} of {all} rows checked are wrong ({untouched} stored nothing): {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                });
                tries.push(Try { what: name(format!("{way}, time {round} of {ROUNDS}")), program: kernels[0].kernel.words.clone(), registers: kernels[0].kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(operations), poison, check: Some(check), shared: kernels[0].shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: kernels[1..].iter().map(|k| k.kernel.words.clone()).collect() });
            }
            Ok(())
        };
        for bits in [4u8, 2] {
            let layout = Layout { ticket_bits: bits };
            let be = |e: bags::Error| format!("step {n}: the {bits}-bit bags: {e}");
            let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, T_N).map_err(be)?);
            let bag_units = T_N / bag_weights;
            let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
            let bag_count = T_M * bag_units;
            let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
            // The words of a row's bags, in each layout.
            let in_rows = |row: u32| -> Vec<u32> { (0..row_words as u64).map(|k| ticketbase::word(&words, row as u64 * row_words as u64 + k)).collect() };
            let interleaved = |row: u32| -> Vec<u32> { (0..bag_units).flat_map(|k| { let u = roads::unit_index(row, k, bag_units); (0..4u64).map(move |w| ticketbase::word(&words, 4 * u + w)) }).collect() };
            for road in ["rows", "interleaved"] {
                let lanes = road == "interleaved";
                let row_bags = |row: u32| if lanes { interleaved(row) } else { in_rows(row) };
                let mut fused: Vec<u32> = Vec::with_capacity(rows.len());
                let mut looked: Vec<u32> = Vec::with_capacity(rows.len());
                for row in &rows {
                    let rb = row_bags(*row);
                    fused.push(bags::row_sum(&layout, &rb, T_N, &codebook, &xs, ACC, &fma).map_err(be)?.to_bits());
                    if !lanes {
                        looked.push(ticketlut::row_sum(&layout, &rb, T_N, &codebook, &xs, ACC, &|a, b| a * b, &|a, b| a + b).to_bits());
                    }
                }
                // The plain weights for this layout, decoded on the card from the bags.
                {
                    let what = name(format!("proper, {bits}-bit, {road}: the bags decoded to plain floats on the card (1 GiB)"));
                    let built = if lanes { roads::decode(&layout, bags_va, plain_va, T_M, T_N, &codebook, 1024).map_err(|e| te(what, e.to_string()))? } else { ticketbase::decode_bags(&layout, bags_va, plain_va, bag_count, &codebook, 1024).map_err(|e| te(what, e.to_string()))? };
                    let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te(what, e.to_string()))?;
                    // (row, column) -> the 32-bit word of the plain weights that must hold it, and its value.
                    let probes: Vec<(u64, u32)> = [(0u32, 0u32), (31, 5), (32, T_N - 1), (T_M / 2 + 3, 1234), (T_M - 1, T_N - 1)].iter().map(|&(row, j)| {
                        let rb = row_bags(row);
                        let (k, position) = ((j / bag_weights) as usize, j % bag_weights);
                        let four = [rb[4 * k], rb[4 * k + 1], rb[4 * k + 2], rb[4 * k + 3]];
                        let value = codebook[bags::ticket(&layout, &four, position).unwrap_or(0) as usize].to_bits();
                        let word = if lanes { 4 * roads::unit_index(row, j / 4, T_N / 4) + (j % 4) as u64 } else { row as u64 * T_N as u64 + j as u64 };
                        (word, value)
                    }).collect();
                    let check: Check = Box::new(move |read| {
                        let mut bad = Vec::new();
                        for (word, value) in &probes {
                            let got = read(plain_at + 4 * word)?;
                            if got != *value {
                                bad.push(format!("the weight at word {word} reads {got:#010x}, its ticket's value is {value:#010x}"));
                            }
                        }
                        Ok((bad.is_empty(), if bad.is_empty() { "5 weights read back are their tickets' codebook values, where the layout puts them".to_string() } else { bad.join("; ") }))
                    });
                    tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                }
                let product = |y: u64| Product { w: bags_va, x: x_va, y, m: T_M, n: T_N };
                let label = |way: &str| format!("proper, {bits}-bit, {road}: {way}");
                if lanes {
                    sustained(&label("PLAIN 32-bit floats"), &|y| roads::plain(&Product { w: plain_va, ..product(y) }, BLOCK_X, ACC).map_err(|e| te("the plain product", e.to_string())), &fused, &mut tries)?;
                    sustained(&label("tickets, codebook in shared memory (4a)"), &|y| roads::booth(&layout, &product(y), &codebook, BLOCK_X, ACC).map_err(|e| te("way 4a", e.to_string())), &fused, &mut tries)?;
                } else {
                    sustained(&label("PLAIN 32-bit floats"), &|y| ticketbase::plain(&Product { w: plain_va, ..product(y) }, BLOCK_X, ACC).map_err(|e| te("the plain product", e.to_string())), &fused, &mut tries)?;
                    sustained(&label("tickets, codebook in shared memory (4a)"), &|y| ticketmv::build(&layout, ticketmv::Way::Booth, &product(y), &codebook, BLOCK_X, ACC).map_err(|e| te("way 4a", e.to_string())), &fused, &mut tries)?;
                    if bits == 2 {
                        sustained(&label("tickets, four values in registers, selects (4b)"), &|y| ticketmv::build(&layout, ticketmv::Way::Pocket, &product(y), &codebook, BLOCK_X, ACC).map_err(|e| te("way 4b", e.to_string())), &fused, &mut tries)?;
                    }
                    {
                        let what = name(label("the table of x times every codebook value (4c)"));
                        let built = ticketlut::make_table(&layout, x_va, table_va, T_N, &codebook, 256).map_err(|e| te(what, e.to_string()))?;
                        let (g, b) = ticketbase::grid(T_N, 256).map_err(|e| te(what, e.to_string()))?;
                        let probes = [(0u64, 0u64), (0, levels as u64 - 1), (T_N as u64 - 1, 0), (T_N as u64 - 1, levels as u64 - 1)];
                        let (cb, xs2) = (codebook.clone(), xs.clone());
                        let check: Check = Box::new(move |read| {
                            let mut bad = Vec::new();
                            for (j, v) in probes {
                                let expected = (xs2[j as usize] * cb[v as usize]).to_bits();
                                let got = read(table_at + 4 * (j * levels as u64 + v))?;
                                if got != expected {
                                    bad.push(format!("entry ({j}, {v}) reads {got:#010x}, x times the value is {expected:#010x}"));
                                }
                            }
                            Ok((bad.is_empty(), if bad.is_empty() { "4 table entries read back are x times the codebook value".to_string() } else { bad.join("; ") }))
                        });
                        tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                    }
                    sustained(&label("tickets, table lookups and adds (4c)"), &|y| ticketlut::build(&layout, &product(y), table_va, BLOCK_X, ACC).map_err(|e| te("way 4c", e.to_string())), &looked, &mut tries)?;
                }
            }
        }
    }

    // THE BENCHMARK (only with --bench): the tuned float matrix product and the "Disguised Bits"
    // matrix product side by side, as the owner asked for it:
    //   - large: C = W * X with 4096 x 4096 x 4096 (W 4096 rows of 4096 weights, X 4096 x 4096
    //     floats), and y = W * x with 65536 rows of 4096 weights;
    //   - the same matrix for both: W is made on the card as bags of tickets; the float
    //     product runs on those bags decoded to plain floats, the ticket product on the bags;
    //   - timed by the card's own clock: every launch's completion mark is asked for as four
    //     words; the time of a kernel is the difference between its mark's time and the mark
    //     before it;
    //   - 104 launches of each way with one doorbell; the median of the 103 differences is the
    //     figure, with the fastest, the slowest and the 10th and 90th percentiles beside it;
    //   - checked against the processor: the launches of a way write in turn to 4 results (8 for
    //     the vector product); the host overwrites the elements it will read in each before
    //     the chain and compares them bit for bit after it. So the last kernel that wrote each
    //     result is checked (4 or 8 of the 104); all 104 run the same code.
    // The ticket kernels are scheduled by the serial rule with delay 15; the float matrix
    // product is run both with that and with NAK's real scheduling (its tuned form, run 28).
    if bench {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::ticketbase::{self, Product, WordRule};
        use vi0_arch::{roads, ticketmm, ticketmv};
        const CHAIN: usize = 104;
        const D: u32 = 4096; // the matrix product's size
        const BLOCK: [u32; 2] = [16, 16];
        let [(bags_at, bags_va), (plain_at, plain_va), (x_at, x_va), (y_at, y_va)] = [t_placed[0], t_placed[1], t_placed[2], t_placed[3]];
        let [(xm_at, xm_va), (wp_at, wp_va)] = [t_placed[5], t_placed[6]];
        let c_placed: Vec<(u64, u64)> = t_placed[7..11].to_vec();
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let x_rule = fpfill::Rule { first: 0x3F00_0000, step: 4, wrap: 1 << 20 };
        let xm_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let xs: Vec<f32> = (0..T_N as u64).map(|j| f32::from_bits(fpfill::value(&x_rule, j))).collect();
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        // The data, made on the card: x, the bags, X.
        let filled = |what: &'static str, at: u64, va: u64, total: u64, rule: fpfill::Rule, tries: &mut Vec<Try>| -> R<()> {
            for (first, count) in fpfill::runs(total, &rule) {
                let kernel = fpfill::fill(va + 4 * first, count, &rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te(what, e.to_string()))?;
                let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te(what, e.to_string()))?;
                let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|e| match read(at + 4 * e) { Ok(got) if got == fpfill::value(&rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what: name(format!("bench: {what}, elements {first}..{}", first + count as u64)), program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            }
            Ok(())
        };
        filled("x filled on the card", x_at, x_va, T_N as u64, x_rule, &mut tries)?;
        filled("X filled on the card", xm_at, xm_va, D as u64 * D as u64, xm_rule, &mut tries)?;
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(Try { what: "bench: the bags made on the card (128 MiB of words by a rule)", program: built.kernel.words, registers: built.kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
        // A chain: CHAIN launches with one doorbell, the kernels given taken in turn.
        let chain = |what: &'static str, kernels: Vec<(Vec<u32>, u32, u32)>, grid: [u32; 3], block: [u32; 3], operations_each: u64, poison: Vec<u64>, check: Check, tries: &mut Vec<Try>| {
            let turn = |q: usize| kernels[q % kernels.len()].0.clone();
            tries.push(Try { what, program: turn(0), registers: kernels[0].1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(operations_each * CHAIN as u64), poison, check: Some(check), shared: kernels[0].2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: true, more: (1..CHAIN).map(turn).collect() });
        };

        // 1. The matrix product, 4096 x 4096 x 4096.
        let mut places: Vec<(u32, u32)> = vec![(0, 0), (0, D - 1), (D - 1, 0), (D - 1, D - 1)];
        let mut seed = 0x9E37_79B9u32 ^ D;
        while places.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push(((seed >> 8) % D, (seed >> 20) % D));
        }
        let (mm_grid, mm_block) = fpkernels::grid_for_matrix(D, D, BLOCK).map_err(|e| te("the grid", e.to_string()))?;
        let mm_operations = 2 * D as u64 * D as u64 * D as u64;
        for bits in [4u8, 2] {
            let layout = Layout { ticket_bits: bits };
            let be = |e: bags::Error| format!("step {n}: the {bits}-bit bags: {e}");
            let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, D).map_err(be)?);
            let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
            // Weight i of W (row i / D, column i % D), from its ticket.
            let cb = codebook.clone();
            let weight = move |i: u64| -> f32 {
                let (row, j) = (i / D as u64, (i % D as u64) as u32);
                let first = row * row_words as u64 + 4 * (j / bag_weights) as u64;
                let bag = [ticketbase::word(&words, first), ticketbase::word(&words, first + 1), ticketbase::word(&words, first + 2), ticketbase::word(&words, first + 3)];
                cb[bags::ticket(&layout, &bag, j % bag_weights).unwrap_or(0) as usize]
            };
            let expected: Vec<u32> = places.iter().map(|&(row, col)| fpmatmul::element(&weight, &|i| f32::from_bits(fpfill::value(&xm_rule, i)), D, D, row, col, 4, &fma).to_bits()).collect();
            let c_check = |expected: Vec<u32>, places: Vec<(u32, u32)>, c_placed: Vec<(u64, u64)>| -> (Vec<u64>, Check) {
                let poison: Vec<u64> = c_placed.iter().flat_map(|(at, _)| places.iter().map(move |&(row, col)| at + 4 * (row as u64 * D as u64 + col as u64))).collect();
                let check: Check = Box::new(move |read| {
                    let mut bad = Vec::new();
                    for (r, (at, _)) in c_placed.iter().enumerate() {
                        for (&(row, col), bits) in places.iter().zip(&expected) {
                            let got = read(at + 4 * (row as u64 * D as u64 + col as u64))?;
                            if got != *bits {
                                bad.push(format!("result {r}: C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                            }
                        }
                    }
                    let all = c_placed.len() * places.len();
                    Ok((bad.is_empty(), if bad.is_empty() { format!("{all} of {all} elements checked ({} in each of {} results) are bit for bit the processor's", places.len(), c_placed.len()) } else { format!("{} of {all} elements checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                });
                (poison, check)
            };
            if bits == 4 {
                // The plain weights for the float product: the bags decoded on the card.
                let what = "bench: the 4096 x 4096 bags decoded to plain floats on the card";
                let bag_count = D * (D / bag_weights);
                let built = ticketbase::decode_bags(&layout, bags_va, wp_va, bag_count, &codebook, 1024).map_err(|e| te(what, e.to_string()))?;
                let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te(what, e.to_string()))?;
                let probes: Vec<(u64, u32)> = [0u64, 31, D as u64 * D as u64 / 2 + 77, D as u64 * D as u64 - 1].iter().map(|i| (*i, weight(*i).to_bits())).collect();
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|(i, v)| match read(wp_at + 4 * i) { Ok(got) if got == *v => None, Ok(got) => Some(format!("weight {i} reads {got:#010x}, its ticket's value is {v:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                for (label, sched) in [("FLOAT matrix product 4096^3, tuned (NAK's real scheduling, 4 accumulators)", Sched::Timed), ("FLOAT matrix product 4096^3, serial scheduling as the ticket product has (4 accumulators)", Sched::Serial { delay: 15 })] {
                    let mut kernels = Vec::new();
                    for (_, c_va) in &c_placed {
                        let k = fpmatmul::build(&fpkernels::Matrices { a: wp_va, b: xm_va, c: *c_va, m: D, k: D, n: D }, BLOCK, &fpmatmul::Tuning { sched, accumulators: 4 }).map_err(|e| te(label, e.to_string()))?;
                        kernels.push((k.words, k.registers, 0));
                    }
                    let (poison, check) = c_check(expected.clone(), places.clone(), c_placed.clone());
                    chain(name(format!("bench: {label}")), kernels, mm_grid, mm_block, mm_operations, poison, check, &mut tries);
                }
            }
            let label = name(format!("bench: TICKET matrix product 4096^3, {bits}-bit tickets, codebook in shared memory ({} MiB of weights instead of 64)", bags::bytes_moved(&layout, D, D).map_err(be)? >> 20));
            let mut kernels = Vec::new();
            for (_, c_va) in &c_placed {
                let b = ticketmm::build(&layout, &ticketmm::Matrices { w: bags_va, x: xm_va, c: *c_va, m: D, k: D, n: D }, &codebook, BLOCK).map_err(|e| te(label, e.to_string()))?;
                kernels.push((b.kernel.words, b.kernel.registers, b.shared_bytes));
            }
            let (poison, check) = c_check(expected, places.clone(), c_placed.clone());
            chain(label, kernels, mm_grid, mm_block, mm_operations, poison, check, &mut tries);
        }

        // 2. Matrix times vector, 65536 rows of 4096 weights, one thread a row.
        const ACC: u8 = 4;
        const BLOCK_X: u32 = 256;
        let mut rows: Vec<u32> = (0..T_M).step_by(64).collect();
        rows.push(T_M - 1);
        let y_bytes = 4 * T_M as u64;
        let (mv_grid, mv_block) = ticketbase::grid(T_M, BLOCK_X).map_err(|e| te("the grid", e.to_string()))?;
        let mv_operations = 2 * T_M as u64 * T_N as u64;
        let y_check = |expected: Vec<u32>, rows: Vec<u32>| -> (Vec<u64>, Check) {
            let poison: Vec<u64> = (0..8u64).flat_map(|q| rows.clone().into_iter().map(move |r| y_at + q * y_bytes + 4 * r as u64)).collect();
            let check: Check = Box::new(move |read| {
                let mut bad = Vec::new();
                for q in 0..8u64 {
                    for (row, bits) in rows.iter().zip(&expected) {
                        let got = read(y_at + q * y_bytes + 4 * *row as u64)?;
                        if got != *bits {
                            bad.push(format!("result {q}: y[{row}] reads {got:#010x}, the processor gets {bits:#010x}"));
                        }
                    }
                }
                let all = 8 * rows.len();
                Ok((bad.is_empty(), if bad.is_empty() { format!("{all} of {all} rows checked ({} in each of 8 results) are bit for bit the processor's", rows.len()) } else { format!("{} of {all} rows checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
            });
            (poison, check)
        };
        let product = |y: u64| Product { w: bags_va, x: x_va, y, m: T_M, n: T_N };
        for bits in [2u8, 4] {
            let layout = Layout { ticket_bits: bits };
            let be = |e: bags::Error| format!("step {n}: the {bits}-bit bags: {e}");
            let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, T_N).map_err(be)?);
            let bag_units = T_N / bag_weights;
            let codebook = bags::codebook_uniform(-1.0, 1.0, levels);
            let in_rows = |row: u32| -> Vec<u32> { (0..row_words as u64).map(|k| ticketbase::word(&words, row as u64 * row_words as u64 + k)).collect() };
            let interleaved = |row: u32| -> Vec<u32> { (0..bag_units).flat_map(|k| { let u = roads::unit_index(row, k, bag_units); (0..4u64).map(move |w| ticketbase::word(&words, 4 * u + w)) }).collect() };
            let sums = |bags_of: &dyn Fn(u32) -> Vec<u32>| -> R<Vec<u32>> { rows.iter().map(|r| bags::row_sum(&layout, &bags_of(*r), T_N, &codebook, &xs, ACC, &fma).map(|v| v.to_bits()).map_err(be)).collect() };
            if bits == 2 {
                // The float product at its best: the interleaved layout, on the bags decoded for it.
                let what = "bench: the 65536 x 4096 bags (2-bit, interleaved) decoded to plain floats on the card (1 GiB)";
                let built = roads::decode(&layout, bags_va, plain_va, T_M, T_N, &codebook, 1024).map_err(|e| te(what, e.to_string()))?;
                let (g, b) = ticketbase::grid(T_M * bag_units, 1024).map_err(|e| te(what, e.to_string()))?;
                let probes: Vec<(u64, u32)> = [(0u32, 0u32), (31, 5), (32, T_N - 1), (T_M - 1, T_N - 1)].iter().map(|&(row, j)| {
                    let rb = interleaved(row);
                    let k = (j / bag_weights) as usize;
                    let value = codebook[bags::ticket(&layout, &[rb[4 * k], rb[4 * k + 1], rb[4 * k + 2], rb[4 * k + 3]], j % bag_weights).unwrap_or(0) as usize].to_bits();
                    (4 * roads::unit_index(row, j / 4, T_N / 4) + (j % 4) as u64, value)
                }).collect();
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|(w, v)| match read(plain_at + 4 * w) { Ok(got) if got == *v => None, Ok(got) => Some(format!("the weight at word {w} reads {got:#010x}, its ticket's value is {v:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values, where the layout puts them".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                let label = "bench: FLOAT matrix times vector 65536 x 4096, interleaved layout (1024 MiB of weights)";
                let mut kernels = Vec::new();
                for q in 0..8u64 {
                    let b = roads::plain(&Product { w: plain_va, ..product(y_va + q * y_bytes) }, BLOCK_X, ACC).map_err(|e| te(label, e.to_string()))?;
                    kernels.push((b.kernel.words, b.kernel.registers, b.shared_bytes));
                }
                let (poison, check) = y_check(sums(&interleaved)?, rows.clone());
                chain(label, kernels, mv_grid, mv_block, mv_operations, poison, check, &mut tries);
            }
            let label = name(format!("bench: TICKET matrix times vector 65536 x 4096, {bits}-bit tickets, codebook in shared memory ({} MiB of weights)", bags::bytes_moved(&layout, T_M, T_N).map_err(be)? >> 20));
            let mut kernels = Vec::new();
            for q in 0..8u64 {
                let b = ticketmv::build(&layout, ticketmv::Way::Booth, &product(y_va + q * y_bytes), &codebook, BLOCK_X, ACC).map_err(|e| te(label, e.to_string()))?;
                kernels.push((b.kernel.words, b.kernel.registers, b.shared_bytes));
            }
            let (poison, check) = y_check(sums(&in_rows)?, rows.clone());
            chain(label, kernels, mv_grid, mv_block, mv_operations, poison, check, &mut tries);
        }
    }

    // THE FULL BENCHMARK (only with --full), as the owner asked for it: large square matrix
    // products, C = W * X with 4096 and with 8192 rows and columns, for three kernels:
    //   PLAIN: the float product as first written (vi0_arch::fpkernels::matmul: one accumulator,
    //          the serial rule);
    //   TUNED: the float product built for speed (vi0_arch::fpmatmul: several accumulators,
    //          NAK's real scheduling);
    //   GLADIATOR: the owner's "Disguised Bits" on top of the tuned product: W as 2- or 4-bit
    //          tickets in 128-bit bags, the codebook in shared memory, each ticket swapped for
    //          its value in registers (vi0_arch::ticketmm), with NAK's real scheduling.
    // Best settings for each: every kernel is first launched 12 times in each of its settings
    // (the shape of a thread block; accumulators; ticket bits) on the 4096 matrices; then, for
    // each size, 104 launches of the setting whose median was best and whose result was right.
    // Timed by the card's own clock (four-word completion marks), the median of the 103
    // differences; each launch's result checked: the 104 write in turn to 4 results, of each
    // of which 64 elements were overwritten before and are compared bit for bit with the
    // processor after. W is one matrix a size, made on the card as bags and decoded on the
    // card for the float kernels (from its 4-bit reading; the 2-bit reading of the same bags is
    // another matrix of the same kind, checked on its own). A multiply-add counts as two
    // operations; the share is of 29 teraflops, the card's nominal peak in 32-bit floats.
    // The gladiator with the real scheduling has never run: it goes last, and before it the
    // gladiator with the serial rule (run 33) is measured the same way, so a figure for it
    // exists whatever the new scheduling does.
    if full {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::ticketbase::{self, WordRule};
        use vi0_arch::ticketmm;
        const CHAIN: usize = 104;
        const SWEEP: usize = 12;
        let (bags_at, bags_va) = f_placed[0];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let xm_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        // The bags.
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(Try { what: "full: the bags made on the card (128 MiB of words by a rule)", program: built.kernel.words, registers: built.kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
        // What one size needs to build and check its kernels.
        struct Size {
            d: u32,
            x_va: u64,
            wp_va: u64,
            c: Vec<(u64, u64)>,
            places: Vec<(u32, u32)>,
            expected: std::collections::HashMap<(u8, u8), Vec<u32>>, // (ticket bits of the matrix, accumulators) -> the 64 elements
        }
        let layouts = [Layout { ticket_bits: 4 }, Layout { ticket_bits: 2 }];
        let mut sizes: Vec<Size> = Vec::new();
        for (si, d) in FULL_SIZES.into_iter().enumerate() {
            let at = |k: usize| f_placed[1 + 6 * si + k];
            let ((x_at, x_va), (wp_at, wp_va)) = (at(0), at(1));
            let c: Vec<(u64, u64)> = (2..6).map(at).collect();
            // X, filled on the card.
            for (first, count) in fpfill::runs(d as u64 * d as u64, &xm_rule) {
                let kernel = fpfill::fill(x_va + 4 * first, count, &xm_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling X", e.to_string()))?;
                let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te("filling X", e.to_string()))?;
                let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&xm_rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what: name(format!("full: X of {d} filled on the card, elements {first}..{}", first + count as u64)), program: kernel.words, registers: kernel.registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            }
            // Weight i of W (row i / d, column i % d) in the reading of each layout.
            let weight_of = |layout: Layout| -> R<Box<dyn Fn(u64) -> f32>> {
                let be = |e: bags::Error| format!("step {n}: the bags: {e}");
                let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, d).map_err(be)?);
                let cb = bags::codebook_uniform(-1.0, 1.0, levels);
                Ok(Box::new(move |i: u64| -> f32 {
                    let (row, j) = (i / d as u64, (i % d as u64) as u32);
                    let first = row * row_words as u64 + 4 * (j / bag_weights) as u64;
                    let bag = [ticketbase::word(&words, first), ticketbase::word(&words, first + 1), ticketbase::word(&words, first + 2), ticketbase::word(&words, first + 3)];
                    cb[bags::ticket(&layout, &bag, j % bag_weights).unwrap_or(0) as usize]
                }))
            };
            let mut places: Vec<(u32, u32)> = vec![(0, 0), (0, d - 1), (d - 1, 0), (d - 1, d - 1)];
            let mut seed = 0x9E37_79B9u32 ^ d;
            while places.len() < 64 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                places.push(((seed >> 8) % d, (seed >> 20) % d));
            }
            let mut expected = std::collections::HashMap::new();
            for (bits, accumulators) in [(4u8, 1u8), (4, 2), (4, 4), (2, 4)] {
                let weight = weight_of(Layout { ticket_bits: bits })?;
                let values: Vec<u32> = places.iter().map(|&(row, col)| fpmatmul::element(&*weight, &|i| f32::from_bits(fpfill::value(&xm_rule, i)), d, d, row, col, accumulators, &fma).to_bits()).collect();
                expected.insert((bits, accumulators), values);
            }
            // The plain W for the float kernels: the 4-bit bags decoded on the card.
            {
                let layout = layouts[0];
                let what = name(format!("full: the {d} x {d} bags decoded to plain floats on the card"));
                let weight = weight_of(layout)?;
                let bag_count = d * (d / 32);
                let codebook = bags::codebook_uniform(-1.0, 1.0, 16);
                let built = ticketbase::decode_bags(&layout, bags_va, wp_va, bag_count, &codebook, 1024).map_err(|e| te(what, e.to_string()))?;
                let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te(what, e.to_string()))?;
                let total = d as u64 * d as u64;
                let probes: Vec<(u64, u32)> = [0u64, 31, total / 2 + 77, total - 1].iter().map(|i| (*i, weight(*i).to_bits())).collect();
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|(i, v)| match read(wp_at + 4 * i) { Ok(got) if got == *v => None, Ok(got) => Some(format!("weight {i} reads {got:#010x}, its ticket's value is {v:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values".to_string() } else { bad.join("; ") }))
                });
                tries.push(Try { what, program: built.kernel.words, registers: built.kernel.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.shared_bytes, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
            }
            sizes.push(Size { d, x_va, wp_va, c, places, expected });
        }
        // A setting of a kernel, and the kernel built for it at a size and a result.
        #[derive(Clone, Copy, PartialEq)]
        enum Family { Plain, Tuned, Gladiator { timed: bool } }
        #[derive(Clone, Copy)]
        struct Setting { family: Family, block: [u32; 2], accumulators: u8, bits: u8 }
        let blocks: [[u32; 2]; 4] = [[16, 16], [32, 8], [32, 32], [8, 32]];
        let mut settings: Vec<Setting> = Vec::new();
        for block in blocks {
            settings.push(Setting { family: Family::Plain, block, accumulators: 1, bits: 4 });
        }
        for accumulators in [4u8, 2] {
            for block in blocks {
                settings.push(Setting { family: Family::Tuned, block, accumulators, bits: 4 });
            }
        }
        for timed in [false, true] {
            for bits in [2u8, 4] {
                for block in [blocks[0], blocks[1], blocks[2]] {
                    settings.push(Setting { family: Family::Gladiator { timed }, block, accumulators: 4, bits });
                }
            }
        }
        let label = |st: &Setting| -> String {
            let shape = format!("blocks of {} x {} threads", st.block[0], st.block[1]);
            match st.family {
                Family::Plain => format!("PLAIN float product, {shape}"),
                Family::Tuned => format!("TUNED float product, {} accumulators, {shape}", st.accumulators),
                Family::Gladiator { timed } => format!("GLADIATOR, {}-bit tickets, {}, {shape}", st.bits, if timed { "NAK's real scheduling" } else { "serial rule" }),
            }
        };
        let build = |st: &Setting, size: &Size, c_va: u64| -> R<(Vec<u32>, u32, u32)> {
            let d = size.d;
            match st.family {
                Family::Plain => {
                    let k = fpkernels::matmul(&fpkernels::Matrices { a: size.wp_va, b: size.x_va, c: c_va, m: d, k: d, n: d }, st.block).map_err(|e| te("the plain product", e.to_string()))?;
                    Ok((k.words, k.registers, 0))
                }
                Family::Tuned => {
                    let k = fpmatmul::build(&fpkernels::Matrices { a: size.wp_va, b: size.x_va, c: c_va, m: d, k: d, n: d }, st.block, &fpmatmul::Tuning { sched: Sched::Timed, accumulators: st.accumulators }).map_err(|e| te("the tuned product", e.to_string()))?;
                    Ok((k.words, k.registers, 0))
                }
                Family::Gladiator { timed } => {
                    let layout = Layout { ticket_bits: st.bits };
                    let codebook = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).map_err(|e| te("the gladiator", e.to_string()))?);
                    let b = ticketmm::build(&layout, &ticketmm::Matrices { w: bags_va, x: size.x_va, c: c_va, m: d, k: d, n: d }, &codebook, st.block).map_err(|e| te("the gladiator", e.to_string()))?;
                    let mut out = b.kernel.words;
                    if timed {
                        let mut code: Vec<sm70::Inst> = out.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
                        sm70timed::apply(&mut code).map_err(|e| te("the gladiator's real scheduling", e.to_string()))?;
                        out = code.concat();
                    }
                    Ok((out, b.kernel.registers, b.shared_bytes))
                }
            }
        };
        let c_check = |size: &Size, st: &Setting, results: usize| -> (Vec<u64>, Check) {
            let d = size.d as u64;
            let matrix_bits = if matches!(st.family, Family::Gladiator { .. }) { st.bits } else { 4 };
            let expected = size.expected[&(matrix_bits, st.accumulators)].clone();
            let (places, c) = (size.places.clone(), size.c[..results].to_vec());
            let poison: Vec<u64> = c.iter().flat_map(|(at, _)| places.iter().map(move |&(row, col)| at + 4 * (row as u64 * d + col as u64))).collect();
            let check: Check = Box::new(move |read| {
                let mut bad = Vec::new();
                for (r, (at, _)) in c.iter().enumerate() {
                    for (&(row, col), bits) in places.iter().zip(&expected) {
                        let got = read(at + 4 * (row as u64 * d + col as u64))?;
                        if got != *bits {
                            bad.push(format!("result {r}: C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                        }
                    }
                }
                let all = c.len() * places.len();
                Ok((bad.is_empty(), if bad.is_empty() { format!("{all} of {all} elements checked ({} in each of {} results) are bit for bit the processor's", places.len(), c.len()) } else { format!("{} of {all} elements checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
            });
            (poison, check)
        };
        let operations = |d: u32| 2 * d as u64 * d as u64 * d as u64;
        // The settings tried, 12 launches each on the 4096 matrices, writing to the first result.
        let sweep_name = |st: &Setting| name(format!("full, settings: {}", label(st)));
        let sweep = |st: &Setting, tries: &mut Vec<Try>| -> R<()> {
            let size = &sizes[0];
            let (program, registers, shared) = build(st, size, size.c[0].1)?;
            let (grid, block) = fpkernels::grid_for_matrix(size.d, size.d, st.block).map_err(|e| te("the grid", e.to_string()))?;
            let (poison, check) = c_check(size, st, 1);
            tries.push(Try { what: sweep_name(st), program: program.clone(), registers, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(operations(size.d) * SWEEP as u64), poison, check: Some(check), shared, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: true, more: vec![program; SWEEP - 1] });
            Ok(())
        };
        // 104 launches of the best setting of a family at a size, the launches writing in turn to the four results.
        let long = |what: &'static str, family: Family, size: &Size, tries: &mut Vec<Try>| -> R<()> {
            let mut choose = Vec::new();
            for st in settings.iter().filter(|st| st.family == family) {
                let mut four = Vec::new();
                for (_, c_va) in &size.c {
                    four.push(build(st, size, *c_va)?);
                }
                let (grid, block) = fpkernels::grid_for_matrix(size.d, size.d, st.block).map_err(|e| te("the grid", e.to_string()))?;
                let (_, check) = c_check(size, st, 4);
                choose.push(Candidate { measured_by: sweep_name(st), programs: (0..CHAIN).map(|q| four[q % 4].0.clone()).collect(), registers: four[0].1, grid, block, shared: four[0].2, check, barriers: 0, rezero: Vec::new() });
            }
            let poison = c_check(size, &settings[0], 4).0;
            tries.push(Try { what, program: Vec::new(), registers: 0, grid: [1, 1, 1], block: [1, 1, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(operations(size.d) * CHAIN as u64), poison, check: None, shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose, stamps: true, more: Vec::new() });
            Ok(())
        };
        let serial = Family::Gladiator { timed: false };
        let real = Family::Gladiator { timed: true };
        for st in settings.iter().filter(|st| st.family != real) {
            sweep(st, &mut tries)?;
        }
        for size in &sizes {
            let d = size.d;
            long(name(format!("FULL {d} x {d}: PLAIN float product, best setting")), Family::Plain, size, &mut tries)?;
            long(name(format!("FULL {d} x {d}: TUNED float product, best setting")), Family::Tuned, size, &mut tries)?;
            long(name(format!("FULL {d} x {d}: GLADIATOR with the serial rule, best setting")), serial, size, &mut tries)?;
        }
        // The part that has never run: the gladiator with NAK's real scheduling.
        for st in settings.iter().filter(|st| st.family == real) {
            sweep(st, &mut tries)?;
        }
        for size in &sizes {
            let d = size.d;
            long(name(format!("FULL {d} x {d}: GLADIATOR (tickets on top of the tuned product: NAK's real scheduling), best setting")), real, size, &mut tries)?;
        }
    }

    // THE PEAK RUN (only with --peak): the stable teraflops VO gets out of the whole card, set
    // against the card's nominal maximum (29 teraflops in 32-bit floats). The kernel does
    // nothing but fused multiply-adds on registers (two operations each), 16 a round, with a
    // counter, a compare and a branch a round and no memory in the loop; NAK's real
    // scheduling. Settings: how many threads (65536 to 16 million), how they are grouped, and
    // how many chains of multiply-adds a thread has that do not wait for each other (1, 2 or
    // 4). Every setting is 104 launches with one doorbell, timed by the card's own clock: the
    // median of the 103 differences, with the spread beside it. Every thread stores its result
    // at a word of its own; the launches write in turn to four results, whose words (all of
    // them up to 65536 threads, a spread sample of 65536 above that) are overwritten before
    // the chain and compared with the processor's after it. A launch is sized to take about
    // 50 ms at 14 teraflops.
    if peak {
        const CHAIN: usize = 104;
        const PER_ROUND: u32 = 16;
        let (mul, add) = (0.999_999f32, 0.5f32);
        let fe = |e: sm70fp::Error| format!("step {n}: the peak kernel: {e}");
        // (blocks, threads a block, chains a thread)
        let settings: [(u32, u32, u8); 10] = [
            (256, 256, 1), (4096, 256, 1), (1024, 1024, 1), (16384, 256, 1), (32768, 512, 1),
            (4096, 256, 2), (4096, 256, 4), (16384, 256, 4), (8192, 128, 1), (8192, 128, 4),
        ];
        for (blocks, block_x, chains) in settings {
            let threads = blocks as u64 * block_x as u64;
            // About 7e11 operations a launch.
            let rounds = ((7e11 / (threads as f64 * PER_ROUND as f64 * 2.0)).round() as u32).max(16);
            let what: &'static str = Box::leak(format!("PEAK: {threads} threads ({blocks} blocks of {block_x}), {chains} chain(s) a thread, {rounds} rounds").into_boxed_str());
            // What a chain ends with after its share of the multiply-adds, and the sum of the chains.
            let mut end = 1.0f32;
            for _ in 0..rounds as u64 * (PER_ROUND / chains as u32) as u64 {
                end = end.mul_add(mul, add);
            }
            let expected = match chains { 1 => end, 2 => end + end, _ => (end + end) + (end + end) }.to_bits();
            let build = |out_va: u64| -> R<Vec<u32>> {
                // R0 counter, R10 4 * the thread's number, R7 the multiplier, R8 the addend, R6 and R12.. the accumulators.
                let acc = |c: u8| if c == 0 { 6 } else { 11 + c };
                let mut l: Vec<sm70::Inst> = vec![
                    sm70ops::s2r(10, sm70ops::SV_CTAID_X).map_err(o)?,
                    sm70ops::s2r(11, sm70ops::SV_TID_X).map_err(o)?,
                    sm70fp::imad_imm(10, 10, block_x, 11).map_err(fe)?,
                    sm70ops::shl_imm(10, 10, 2).map_err(o)?,
                    sm70::mov_imm(0, 0).map_err(e)?,
                    sm70::mov_imm(7, mul.to_bits()).map_err(e)?,
                    sm70::mov_imm(8, add.to_bits()).map_err(e)?,
                ];
                for c in 0..chains {
                    l.push(sm70::mov_imm(acc(c), 1.0f32.to_bits()).map_err(e)?);
                }
                let top = l.len();
                for i in 0..PER_ROUND {
                    let r = acc((i % chains as u32) as u8);
                    l.push(sm70fp::ffma(r, r, 7, 8).map_err(fe)?);
                }
                l.push(sm70ops::iadd3_imm(0, 0, 1).map_err(o)?);
                l.push(sm70ops::isetp_imm(0, sm70ops::Cmp::Lt, false, 0, rounds).map_err(o)?);
                l.push(sm70ops::bra(-16 * (l.len() + 1 - top) as i32, Some((0, false))).map_err(o)?);
                if chains >= 2 {
                    l.push(sm70fp::fadd(6, 6, acc(1)).map_err(fe)?);
                }
                if chains == 4 {
                    l.push(sm70fp::fadd(acc(2), acc(2), acc(3)).map_err(fe)?);
                    l.push(sm70fp::fadd(6, 6, acc(2)).map_err(fe)?);
                }
                l.push(sm70::mov_imm(2, out_va as u32).map_err(e)?);
                l.push(sm70ops::iadd3(2, 2, 10).map_err(o)?);
                l.push(sm70::mov_imm(3, (out_va >> 32) as u32).map_err(e)?);
                l.push(sm70::nop());
                l.push(sm70::store_global_32(2, 6, 0).map_err(e)?);
                l.push(sm70::exit());
                sm70timed::apply(&mut l).map_err(|e| format!("step {n}: the peak kernel's scheduling: {e}"))?;
                Ok(l.concat())
            };
            let mut four = Vec::new();
            for (_, va) in &p_placed {
                four.push(build(*va)?);
            }
            // The threads read back: all of them, or 65536 spread evenly with the last.
            let step = (threads / 65536).max(1);
            let mut read: Vec<u64> = (0..threads).step_by(step as usize).collect();
            if read.last() != Some(&(threads - 1)) {
                read.push(threads - 1);
            }
            let results = p_placed.clone();
            // Poison and check a quarter of them in each result, so the host's reads stay few.
            let per: Vec<u64> = read.iter().step_by(4).copied().collect();
            let poison: Vec<u64> = results.iter().flat_map(|(at, _)| per.iter().map(move |i| at + 4 * i)).collect();
            let check: Check = Box::new(move |reader| {
                let (mut wrong, mut untouched, mut first) = (0usize, 0usize, String::new());
                for (r, (at, _)) in results.iter().enumerate() {
                    for i in &per {
                        let got = reader(at + 4 * i)?;
                        if got != expected {
                            wrong += 1;
                            if got == 0xDEAD_BEEF {
                                untouched += 1;
                            }
                            if first.is_empty() {
                                first = format!("result {r}, thread {i}: {got:#010x} = {:e}, the processor gets {expected:#010x} = {:e}", f32::from_bits(got), f32::from_bits(expected));
                            }
                        }
                    }
                }
                let all = results.len() * per.len();
                Ok((wrong == 0, if wrong == 0 { format!("all {all} threads read ({} in each of 4 results, of {threads} launched) did all their rounds", per.len()) } else { format!("{wrong} of {all} threads read did NOT end with the right number ({untouched} stored nothing); the first: {first}") }))
            });
            let registers = 11 + chains as u32 + 1 + sm70::RESERVED_GPRS;
            tries.push(Try { what, program: four[0].clone(), registers, grid: [blocks, 1, 1], block: [block_x, 1, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(CHAIN as u64 * threads * rounds as u64 * PER_ROUND as u64 * 2), poison, check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: true, more: (1..CHAIN).map(|q| four[q % 4].clone()).collect() });
        }
    }

    // THE STEADY RUN (only with --steady), as the owner asked for it: stable throughput, not
    // bursts. Each kernel (plain float, tuned float, gladiator) computes the 8192 x 8192 x 8192
    // product over and over without a pause for well over 70 seconds: the product is cut into 8
    // bands of 1024 rows, each band a launch, and the launches of one kernel go out with one
    // doorbell, band after band, round after round. Every launch's completion mark carries the
    // card's own time, so the work done is known at a few points a second; the throughput is
    // sampled in one-second windows, the first 10 seconds after the first launch left out, 60
    // samples: their median, lowest and highest. The settings are run 34's best (plain: blocks
    // of 32 x 8; tuned: 4 accumulators, 16 x 16, NAK's real scheduling; gladiator: 2-bit tickets,
    // 16 x 16, NAK's real scheduling). All bands write into one result, of which 64 elements,
    // overwritten before the chain, are compared bit for bit with the processor after it.
    // The card's clock during a kernel's run: before and after each chain a launch of one thread
    // reads the 64-bit cycle counter of its processor core group (system value CLOCK, read with
    // CS2R as NAK encodes it; this instruction has never run on the card, so the first of these
    // launches is the first thing after the data is made) and stores it; with the card's
    // nanosecond time in those launches' marks, cycles per second over the chain follow.
    if steady {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::ticketbase::{self, WordRule};
        use vi0_arch::ticketmm;
        const D: u32 = 8192;
        const BAND: u32 = 1024;
        let (bags_at, bags_va) = f_placed[0];
        let ((x_at, x_va), (wp_at, wp_va), (c_at, c_va)) = (f_placed[7], f_placed[8], f_placed[9]);
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let xm_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let plain_try = |what: &'static str, built: (Vec<u32>, u32, u32), grid: [u32; 3], block: [u32; 3], check: Check| Try { what, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: Vec::new(), check: Some(check), shared: built.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() };
        // The data: the bags, X, and the plain W decoded from the 4-bit reading of the bags.
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try("steady: the bags made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, check));
        }
        for (first, count) in fpfill::runs(D as u64 * D as u64, &xm_rule) {
            let kernel = fpfill::fill(x_va + 4 * first, count, &xm_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling X", e.to_string()))?;
            let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te("filling X", e.to_string()))?;
            let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&xm_rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try(name(format!("steady: X filled on the card, elements {first}..{}", first + count as u64)), (kernel.words, kernel.registers, 0), grid, block, check));
        }
        let weight_of = |layout: Layout| -> R<Box<dyn Fn(u64) -> f32>> {
            let be = |e: bags::Error| format!("step {n}: the bags: {e}");
            let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, D).map_err(be)?);
            let cb = bags::codebook_uniform(-1.0, 1.0, levels);
            Ok(Box::new(move |i: u64| -> f32 {
                let (row, j) = (i / D as u64, (i % D as u64) as u32);
                let first = row * row_words as u64 + 4 * (j / bag_weights) as u64;
                let bag = [ticketbase::word(&words, first), ticketbase::word(&words, first + 1), ticketbase::word(&words, first + 2), ticketbase::word(&words, first + 3)];
                cb[bags::ticket(&layout, &bag, j % bag_weights).unwrap_or(0) as usize]
            }))
        };
        let (four, two) = (Layout { ticket_bits: 4 }, Layout { ticket_bits: 2 });
        {
            let weight = weight_of(four)?;
            let bag_count = D * (D / 32);
            let built = ticketbase::decode_bags(&four, bags_va, wp_va, bag_count, &bags::codebook_uniform(-1.0, 1.0, 16), 1024).map_err(|e| te("decoding the bags", e.to_string()))?;
            let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te("decoding the bags", e.to_string()))?;
            let total = D as u64 * D as u64;
            let probes: Vec<(u64, u32)> = [0u64, 31, total / 2 + 77, total - 1].iter().map(|i| (*i, weight(*i).to_bits())).collect();
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|(i, v)| match read(wp_at + 4 * i) { Ok(got) if got == *v => None, Ok(got) => Some(format!("weight {i} reads {got:#010x}, its ticket's value is {v:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try("steady: the 8192 x 8192 bags decoded to plain floats on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), g, b, check));
        }
        // The clock probe: one thread stores the 64-bit cycle counter (low word, high word).
        let mut probe_number = 0u64;
        let mut clock_probe = |tries: &mut Vec<Try>| -> R<()> {
            let at = 0x200 + 8 * probe_number;
            // CS2R (sm70_encode.rs OpCS2R): opcode 0x805, the destination at 16..24, the system value at 72..80, bit 80 for 64 bits.
            let cs2r: sm70::Inst = [0x805 | 7 << 12 | 4 << 16, 0, 0x50 << 8 | 1 << 16, sm70::nop()[3]];
            let lines = vec![
                (sm70::mov_imm(0, result_va as u32).map_err(e)?, Kind::Fixed),
                (sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?, Kind::Fixed),
                (cs2r, Kind::Fixed),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 4, at as i32).map_err(e)?, Kind::Store),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 5, at as i32 + 4).map_err(e)?, Kind::Store),
                (sm70::exit(), Kind::Exit),
            ];
            let check: Check = Box::new(move |read| {
                let (lo, hi) = (read(result + at)?, read(result + at + 4)?);
                let cycles = lo as u64 | (hi as u64) << 32;
                Ok((cycles != 0, format!("the cycle counter reads {cycles} ({hi:#010x} {lo:#010x})")))
            });
            tries.push(Try { what: name(format!("steady: clock probe {probe_number}")), program: scheduled(&lines)?, registers: 6 + sm70::RESERVED_GPRS, grid: one.0, block: one.1, expects: Vec::new(), arrays: false, floats: None, timed: Some(1), poison: Vec::new(), check: Some(check), shared: 0, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
            probe_number += 1;
            Ok(())
        };
        // The 64 elements checked, and what the processor gets for them in each kernel's order.
        let mut places: Vec<(u32, u32)> = vec![(0, 0), (0, D - 1), (D - 1, 0), (D - 1, D - 1)];
        let mut seed = 0x9E37_79B9u32 ^ D;
        while places.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            places.push(((seed >> 8) % D, (seed >> 20) % D));
        }
        let expect = |layout: Layout, accumulators: u8| -> R<Vec<u32>> {
            let weight = weight_of(layout)?;
            Ok(places.iter().map(|&(row, col)| fpmatmul::element(&*weight, &|i| f32::from_bits(fpfill::value(&xm_rule, i)), D, D, row, col, accumulators, &fma).to_bits()).collect())
        };
        let row_bytes = 4 * D as u64;
        let bands = D / BAND;
        let band_operations = 2 * BAND as u64 * D as u64 * D as u64;
        // (name, launches, the band's kernel, its block, the expected elements)
        type BandKernel<'a> = Box<dyn Fn(u64) -> R<(Vec<u32>, u32, u32)> + 'a>;
        let two_row_words = bags::row_words(&two, D).map_err(|e| te("the bags", e.to_string()))? as u64;
        let two_codebook = bags::codebook_uniform(-1.0, 1.0, 4);
        let families: Vec<(&'static str, usize, [u32; 2], Vec<u32>, BandKernel)> = vec![
            ("STEADY 8192 x 8192: PLAIN float product (blocks 32 x 8)", 170, [32, 8], expect(four, 1)?, Box::new(|r0: u64| {
                let k = fpkernels::matmul(&fpkernels::Matrices { a: wp_va + r0 * row_bytes, b: x_va, c: c_va + r0 * row_bytes, m: BAND, k: D, n: D }, [32, 8]).map_err(|e| te("the plain product", e.to_string()))?;
                Ok((k.words, k.registers, 0))
            })),
            ("STEADY 8192 x 8192: TUNED float product (4 accumulators, blocks 16 x 16, NAK's real scheduling)", 330, [16, 16], expect(four, 4)?, Box::new(|r0: u64| {
                let k = fpmatmul::build(&fpkernels::Matrices { a: wp_va + r0 * row_bytes, b: x_va, c: c_va + r0 * row_bytes, m: BAND, k: D, n: D }, [16, 16], &fpmatmul::Tuning { sched: Sched::Timed, accumulators: 4 }).map_err(|e| te("the tuned product", e.to_string()))?;
                Ok((k.words, k.registers, 0))
            })),
            ("STEADY 8192 x 8192: GLADIATOR (2-bit tickets on the tuned product, blocks 16 x 16, NAK's real scheduling)", 340, [16, 16], expect(two, 4)?, Box::new(|r0: u64| {
                let b = ticketmm::build(&two, &ticketmm::Matrices { w: bags_va + 4 * r0 * two_row_words, x: x_va, c: c_va + r0 * row_bytes, m: BAND, k: D, n: D }, &two_codebook, [16, 16]).map_err(|e| te("the gladiator", e.to_string()))?;
                let mut code: Vec<sm70::Inst> = b.kernel.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
                sm70timed::apply(&mut code).map_err(|e| te("the gladiator's real scheduling", e.to_string()))?;
                Ok((code.concat(), b.kernel.registers, b.shared_bytes))
            })),
        ];
        clock_probe(&mut tries)?;
        for (what, launches, block, expected, band_kernel) in families {
            let mut kernels = Vec::new();
            for band in 0..bands as u64 {
                kernels.push(band_kernel(band * BAND as u64)?);
            }
            let (grid, blk) = fpkernels::grid_for_matrix(BAND, D, block).map_err(|e| te("the grid", e.to_string()))?;
            let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * D as u64 + col as u64)).collect();
            let places2 = places.clone();
            let check: Check = Box::new(move |read| {
                let mut bad = Vec::new();
                for (&(row, col), bits) in places2.iter().zip(&expected) {
                    let got = read(c_at + 4 * (row as u64 * D as u64 + col as u64))?;
                    if got != *bits {
                        bad.push(format!("C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                    }
                }
                Ok((bad.is_empty(), if bad.is_empty() { "64 of 64 elements checked are bit for bit the processor's".to_string() } else { format!("{} of 64 elements checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
            });
            tries.push(Try { what, program: kernels[0].0.clone(), registers: kernels[0].1, grid, block: blk, expects: Vec::new(), arrays: false, floats: None, timed: Some(band_operations * launches as u64), poison, check: Some(check), shared: kernels[0].2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: Some(10.0), choose: Vec::new(), stamps: true, more: (1..launches).map(|q| kernels[q % kernels.len()].0.clone()).collect() });
            clock_probe(&mut tries)?;
        }
    }

    // BENCH_STABLE (only with --bench-stable; scripts/bench_stable.ps1). THE METHOD IS FIXED: do
    // not change what is measured or how; a new question gets a new mode.
    // Every kernel VO has that computes floating point at these sizes, each run IN FULL (one
    // launch is the whole kernel at the size, never a band or a piece), at 4096 and 8192:
    //   1. PLAIN float matmul (fpkernels::matmul, blocks 32 x 8)
    //   2. TUNED float matmul (fpmatmul, 4 accumulators, blocks 16 x 16, NAK's real scheduling)
    //   3. GLADIATOR matmul, 2-bit tickets, on the tuned product (ticketmm + sm70timed)
    //   4. GLADIATOR matmul, 4-bit tickets, on the tuned product
    //   5. FMA loop on registers, 1 chain (fmaloop: run 30's kernel), N x N threads
    //   6. FMA loop on registers, 4 chains
    //   7. FMA loop with tickets: each multiplier swapped in from a ticket (1 chain)
    // For each: first ONE launch whose result is compared with the processor (64 elements of C,
    // or 64 threads' words, overwritten before); only if that is right, the sustained run: a
    // clock probe, then the kernel launched over and over, the card's queue never empty, until 70
    // s of the card's clock have passed, then a clock probe. The first 10 s are left out. A
    // sample is one launch: its operations over the card's time between the mark before it and
    // its own. The same elements are compared again after the run.
    // With --lightning1 the same data and the same method, other kernels: the tuned float product
    // (the product to beat) and the register-tiled product with tiles of 1 x 4, 4 x 4, 8 x 4 and
    // 8 x 8 elements a thread in blocks of 16 x 16 threads, and 8 x 8 in blocks of 8 x 8.
    if stable || lightning {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::fmaloop;
        use vi0_arch::tilemm;
        use vi0_arch::ticketbase::{self, WordRule};
        use vi0_arch::ticketmm;
        const SUSTAIN: f64 = 70.0;
        let (bags_at, bags_va) = f_placed[0];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let xm_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let plain_try = |what: &'static str, built: (Vec<u32>, u32, u32), grid: [u32; 3], block: [u32; 3], poison: Vec<u64>, check: Check| Try { what, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison, check: Some(check), shared: built.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() };
        // The clock probes: one thread stores the 64-bit cycle counter (low word, high word).
        let mut probe_number = 0u64;
        let mut clock_probe = || -> R<(Vec<u32>, u64)> {
            let at = 0x200 + 8 * probe_number;
            probe_number += 1;
            // CS2R (sm70_encode.rs OpCS2R): opcode 0x805, the destination at 16..24, the system value at 72..80, bit 80 for 64 bits.
            let cs2r: sm70::Inst = [0x805 | 7 << 12 | 4 << 16, 0, 0x50 << 8 | 1 << 16, sm70::nop()[3]];
            let lines = vec![
                (sm70::mov_imm(0, result_va as u32).map_err(e)?, Kind::Fixed),
                (sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?, Kind::Fixed),
                (cs2r, Kind::Fixed),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 4, at as i32).map_err(e)?, Kind::Store),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 5, at as i32 + 4).map_err(e)?, Kind::Store),
                (sm70::exit(), Kind::Exit),
            ];
            Ok((scheduled(&lines)?, at))
        };
        // The bags.
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try("stable: the bags made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, Vec::new(), check));
        }
        // The loop with tickets has never run on the card in this form: it goes last, at both
        // sizes, so that whatever it does, every other kernel has its figure.
        let mut last: Vec<Try> = Vec::new();
        for (si, d) in FULL_SIZES.into_iter().enumerate() {
            if (lightning_one || light || scout || sniper) && d != 8192 {
                continue;
            }
            let at = |k: usize| f_placed[1 + 6 * si + k];
            let ((x_at, x_va), (wp_at, wp_va), (c_at, c_va)) = (at(0), at(1), at(2));
            // X, filled on the card.
            for (first, count) in fpfill::runs(d as u64 * d as u64, &xm_rule) {
                let kernel = fpfill::fill(x_va + 4 * first, count, &xm_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling X", e.to_string()))?;
                let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te("filling X", e.to_string()))?;
                let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&xm_rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
                });
                tries.push(plain_try(name(format!("stable: X of {d} filled on the card, elements {first}..{}", first + count as u64)), (kernel.words, kernel.registers, 0), grid, block, Vec::new(), check));
            }
            // Weight i of W (row i / d, column i % d) in the reading of each layout.
            let weight_of = |layout: Layout| -> R<Box<dyn Fn(u64) -> f32>> {
                let be = |e: bags::Error| format!("step {n}: the bags: {e}");
                let (bag_weights, levels, row_words) = (bags::bag_weights(&layout).map_err(be)?, bags::levels(&layout).map_err(be)?, bags::row_words(&layout, d).map_err(be)?);
                let cb = bags::codebook_uniform(-1.0, 1.0, levels);
                Ok(Box::new(move |i: u64| -> f32 {
                    let (row, j) = (i / d as u64, (i % d as u64) as u32);
                    let first = row * row_words as u64 + 4 * (j / bag_weights) as u64;
                    let bag = [ticketbase::word(&words, first), ticketbase::word(&words, first + 1), ticketbase::word(&words, first + 2), ticketbase::word(&words, first + 3)];
                    cb[bags::ticket(&layout, &bag, j % bag_weights).unwrap_or(0) as usize]
                }))
            };
            let (four, two) = (Layout { ticket_bits: 4 }, Layout { ticket_bits: 2 });
            // The plain W for the float kernels: the 4-bit bags decoded on the card.
            {
                let weight = weight_of(four)?;
                let bag_count = d * (d / 32);
                let built = ticketbase::decode_bags(&four, bags_va, wp_va, bag_count, &bags::codebook_uniform(-1.0, 1.0, 16), 1024).map_err(|e| te("decoding the bags", e.to_string()))?;
                let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te("decoding the bags", e.to_string()))?;
                let total = d as u64 * d as u64;
                let probes: Vec<(u64, u32)> = [0u64, 31, total / 2 + 77, total - 1].iter().map(|i| (*i, weight(*i).to_bits())).collect();
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|(i, v)| match read(wp_at + 4 * i) { Ok(got) if got == *v => None, Ok(got) => Some(format!("weight {i} reads {got:#010x}, its ticket's value is {v:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values".to_string() } else { bad.join("; ") }))
                });
                tries.push(plain_try(name(format!("stable: the {d} x {d} bags decoded to plain floats on the card")), (built.kernel.words, built.kernel.registers, built.shared_bytes), g, b, Vec::new(), check));
            }
            // The 64 places checked: elements (row, column) of C, or threads row * d + column of the loop.
            let mut places: Vec<(u32, u32)> = vec![(0, 0), (0, d - 1), (d - 1, 0), (d - 1, d - 1)];
            let mut seed = 0x9E37_79B9u32 ^ d;
            while places.len() < 64 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                places.push(((seed >> 8) % d, (seed >> 20) % d));
            }
            let expect = |layout: Layout, accumulators: u8| -> R<Vec<u32>> {
                let weight = weight_of(layout)?;
                Ok(places.iter().map(|&(row, col)| fpmatmul::element(&*weight, &|i| f32::from_bits(fpfill::value(&xm_rule, i)), d, d, row, col, accumulators, &fma).to_bits()).collect())
            };
            // The loop kernels: one thread for each element of an N x N result; the rounds give
            // every launch 2^41 operations (a fraction of a second). Their values grow with every
            // round, so a thread that left its loop early stores another word.
            let rounds = (1u64 << 36) / (d as u64 * d as u64);
            let loop_shape = |chains: u8, tickets: Option<fmaloop::Tickets>| fmaloop::Shape { out: c_va, grid: [d / 16, d / 16], block: [16, 16], chains, per_round: 16, registers_floor: 0, rounds: rounds as u32, mul: 1.0, add: 1.0, tickets, timed: None, trace: None };
            // The tickets of the loop: pairs (v, 16 - v), the codebook 2^(v - 8), so every pair multiplies by 2^a and then by 2^-a.
            let mut codebook = [0f32; 16];
            for (v, value) in codebook.iter_mut().enumerate() {
                *value = 2f32.powi(v as i32 - 8);
            }
            let loop_tickets = fmaloop::Tickets { bag: [0xC4D3_E2F1, 0x8897_A6B5, 0, 0], codebook };
            let matmul_operations = 2 * d as u64 * d as u64 * d as u64;
            let (m_grid, m_block_a) = fpkernels::grid_for_matrix(d, d, [32, 8]).map_err(|e| te("the grid", e.to_string()))?;
            let (t_grid, t_block) = fpkernels::grid_for_matrix(d, d, [16, 16]).map_err(|e| te("the grid", e.to_string()))?;
            let mats = fpkernels::Matrices { a: wp_va, b: x_va, c: c_va, m: d, k: d, n: d };
            let gladiator = |layout: Layout| -> R<(Vec<u32>, u32, u32)> {
                let cb = bags::codebook_uniform(-1.0, 1.0, bags::levels(&layout).map_err(|e| te("the gladiator", e.to_string()))?);
                let b = ticketmm::build(&layout, &ticketmm::Matrices { w: bags_va, x: x_va, c: c_va, m: d, k: d, n: d }, &cb, [16, 16]).map_err(|e| te("the gladiator", e.to_string()))?;
                let mut code: Vec<sm70::Inst> = b.kernel.words.chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
                sm70timed::apply(&mut code).map_err(|e| te("the gladiator's real scheduling", e.to_string()))?;
                Ok((code.concat(), b.kernel.registers, b.shared_bytes))
            };
            let looped = |shape: &fmaloop::Shape| -> R<(Vec<u32>, u32, u32)> {
                let b = fmaloop::build(shape).map_err(|e| te("the multiply-add loop", e.to_string()))?;
                Ok((b.words, b.registers, b.shared_bytes))
            };
            if trace_tile {
                // TRACE-TILE (only with --trace-tile; scripts/trace_tile.ps1): each kernel untraced, then traced.
                let (trace_at, trace_va) = f_placed[3];
                // Differences of two readings of the 32-bit cycle counter; above 2^31 is not a time.
                let diff = |a: u32, b: u32| -> Option<u64> { let d = b.wrapping_sub(a); (d < 1 << 31).then_some(d as u64) };
                let fmt_stats = |name: &str, v: &[u64], total: u64| -> String {
                    if v.is_empty() { return format!("{name}: no readings"); }
                    let sum: u64 = v.iter().sum();
                    format!("{name}: mean {:.1}, min {}, max {} cycles an iteration ({:.2} % of all)", sum as f64 / v.len() as f64, v.iter().min().unwrap(), v.iter().max().unwrap(), 100.0 * sum as f64 / total.max(1) as f64)
                };
                // 1. The Sniper Gun, run 55's best (12.1260).
                let expected = expect(four, 1)?;
                let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * d as u64 + col as u64)).collect();
                let base = vi0_arch::snipermm::Config { tile: tilemm::Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                for traced in [false, true] {
                    let cfg = vi0_arch::snipermm::Config { trace: if traced { Some(trace_va) } else { None }, ..base };
                    let built = vi0_arch::snipermm::build(&mats, &cfg).map_err(|e| te("the Sniper Gun", e.to_string()))?;
                    let (g, b) = vi0_arch::snipermm::grid(&mats, &cfg).map_err(|e| te("the Sniper Gun's grid", e.to_string()))?;
                    let (bl, wa) = vi0_arch::gemvseg::occupancy(built.registers, built.shared_bytes, b[0]);
                    let (sblocks, swarps, tiles, wpt, laps) = vi0_arch::snipermm::trace_layout(&mats, &cfg).map_err(|e| te("the trace's layout", e.to_string()))?;
                    let label = name(format!("SNIPER GUN (snipermm), run 55's best (tile 8 x 8, 8 x 16 threads, depth 16, groups of 8, 2 stages, pad 4, split columns, interleaved loads, banks, reuse, pinned scoreboards){}: {} registers, {} instructions, {} bytes of shared memory, computed occupancy {bl} blocks = {wa} of 48 warps an SM", if traced { format!(", WITH THE TILE-LOOP TRACE ({sblocks} blocks x {swarps} warps recorded, {tiles} tiles, {wpt} readings a tile)") } else { String::new() }, built.registers, built.words.len() / 4, built.shared_bytes));
                    let checker = |deep: bool| -> Check {
                        let (exp, pl) = (expected.clone(), places.clone());
                        Box::new(move |read| {
                            let mut bad = Vec::new();
                            for (&(row, col), bits) in pl.iter().zip(&exp) {
                                let got = read(c_at + 4 * (row as u64 * d as u64 + col as u64))?;
                                if got != *bits {
                                    bad.push(format!("C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                                }
                            }
                            let mut text = String::new();
                            if deep && bad.is_empty() {
                                // phases: 0 VRAM loads asked, 1 LDS, 2 FFMA, 3 shared stores, 4 barrier, 5 overhead (address math, lap counters and branches, the tile's counter and branch)
                                let names = ["BELT: VRAM loads asked (LDG issue)", "LDS fragment loads (step 0 of each lap)", "FFMA block (the later steps' LDS among them)", "BELT: shared stores (their wait for the VRAM loads included)", "BARRIER wait", "LOOP OVERHEAD (address math, lap and tile counters, branches)"];
                                let mut per: Vec<Vec<u64>> = vec![Vec::new(); 6];
                                let mut tile_total: Vec<Vec<u64>> = vec![Vec::new(); tiles as usize];
                                let mut tile_phase: Vec<[u64; 6]> = vec![[0; 6]; tiles as usize];
                                let mut bad_reads = 0u64;
                                for w in 0..(sblocks * swarps) as u64 {
                                    let mut r: Vec<u32> = Vec::with_capacity((tiles * wpt) as usize);
                                    for k in 0..(tiles * wpt) as u64 {
                                        r.push(read(trace_at + 4 * (w * (tiles * wpt) as u64 + k))?);
                                    }
                                    for kt in 0..tiles as usize {
                                        let t = &r[kt * wpt as usize..(kt + 1) * wpt as usize];
                                        let l = laps as usize;
                                        let lap = |k: usize, i: usize| t[2 + 3 * k + i];
                                        let (put, stored, passed) = (t[2 + 3 * l], t[3 + 3 * l], t[4 + 3 * l]);
                                        let mut ph = [Some(0u64); 6];
                                        ph[0] = diff(t[0], t[1]);
                                        let mut lds = Some(0); let mut ffma = Some(0); let mut over = diff(t[1], lap(0, 0));
                                        for k in 0..l {
                                            lds = lds.zip(diff(lap(k, 0), lap(k, 1))).map(|(a, b)| a + b);
                                            ffma = ffma.zip(diff(lap(k, 1), lap(k, 2))).map(|(a, b)| a + b);
                                            if k > 0 { over = over.zip(diff(lap(k - 1, 2), lap(k, 0))).map(|(a, b)| a + b); }
                                        }
                                        over = over.zip(diff(lap(l - 1, 2), put)).map(|(a, b)| a + b);
                                        let next_top = if kt + 1 < tiles as usize { Some(r[(kt + 1) * wpt as usize]) } else { None };
                                        if let Some(nt) = next_top { over = over.zip(diff(passed, nt)).map(|(a, b)| a + b); }
                                        ph[1] = lds; ph[2] = ffma; ph[3] = diff(put, stored); ph[4] = diff(stored, passed); ph[5] = over;
                                        if ph.iter().any(|x| x.is_none()) { bad_reads += 1; continue; }
                                        let ph: Vec<u64> = ph.iter().map(|x| x.unwrap()).collect();
                                        for i in 0..6 { per[i].push(ph[i]); tile_phase[kt][i] += ph[i]; }
                                        tile_total[kt].push(ph.iter().sum());
                                    }
                                }
                                let total: u64 = per.iter().map(|v| v.iter().sum::<u64>()).sum();
                                let n_it = per[0].len() as u64;
                                text.push_str(&format!("; TRACE ({} warps x {tiles} tiles = {n_it} iterations read, {bad_reads} with a reading out of order left out; the last tile's own counter and branch are not timed)", sblocks * swarps));
                                for i in 0..6 { text.push_str(&format!("; {}", fmt_stats(names[i], &per[i], total))); }
                                let ffma_sum: u64 = per[2].iter().sum();
                                text.push_str(&format!("; IN THE FFMA BLOCK {:.3} cycles a multiply-add a warp (1024 a tile), all phases {:.3} cycles a multiply-add", ffma_sum as f64 / (1024.0 * n_it.max(1) as f64), total as f64 / (1024.0 * n_it.max(1) as f64)));
                                let mean_t: Vec<f64> = tile_total.iter().map(|v| v.iter().sum::<u64>() as f64 / v.len().max(1) as f64).collect();
                                let mut order: Vec<usize> = (0..tiles as usize).collect();
                                order.sort_by(|a, b| mean_t[*b].partial_cmp(&mean_t[*a]).unwrap());
                                let mut sorted = mean_t.clone();
                                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                let median = sorted[sorted.len() / 2];
                                let mean_ph = |kt: usize, i: usize| tile_phase[kt][i] as f64 / tile_total[kt].len().max(1) as f64;
                                let median_ph: Vec<f64> = (0..6).map(|i| { let mut v: Vec<f64> = (0..tiles as usize).map(|kt| mean_ph(kt, i)).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }).collect();
                                text.push_str(&format!("; the median tile takes {median:.0} cycles (its phases' medians: {})", (0..6).map(|i| format!("{:.0}", median_ph[i])).collect::<Vec<_>>().join(" / ")));
                                for &kt in order.iter().take(6).chain(order.iter().rev().take(2)) {
                                    let excess: Vec<(usize, f64)> = (0..6).map(|i| (i, mean_ph(kt, i) - median_ph[i])).collect();
                                    let most = excess.iter().cloned().fold((0, f64::MIN), |a, b| if b.1 > a.1 { b } else { a });
                                    text.push_str(&format!("; tile {kt}: {:.0} cycles (mean of the warps), phases {}; most above the median: {} (+{:.0})", mean_t[kt], (0..6).map(|i| format!("{:.0}", mean_ph(kt, i))).collect::<Vec<_>>().join(" / "), names[most.0], most.1));
                                }
                            }
                            Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 elements checked are bit for bit the processor's{text}") } else { bad.join("; ") }))
                        })
                    };
                    let verify = name(format!("verify: {label}"));
                    let b3 = (built.words, built.registers, built.shared_bytes);
                    tries.push(Try { what: verify, program: b3.0.clone(), registers: b3.1, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: poison.clone(), check: Some(checker(false)), shared: b3.2, sustain: None, barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                    tries.push(Try { what: label, program: b3.0, registers: b3.1, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations), poison: poison.clone(), check: Some(checker(traced)), shared: b3.2, sustain: Some(SUSTAIN), barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
                }
                // 2. The champion, the 4-chain FMA loop: 8192 x 8192 threads, 1024 rounds of 16.
                let total_threads = d as u64 * d as u64;
                let mut checked: Vec<u64> = vec![0, 1, 255, 256, total_threads / 2, total_threads - 1];
                let mut seed = 0x9E37_79B9u32;
                while checked.len() < 64 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    checked.push((seed as u64 * 0x1_0001) % total_threads);
                }
                for traced in [false, true] {
                    let shape = fmaloop::Shape { out: c_va, grid: [d / 16, d / 16], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 1024, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: if traced { Some(trace_va) } else { None } };
                    let built = fmaloop::build(&shape).map_err(|e| te("the champion", e.to_string()))?;
                    let (bl, wa) = vi0_arch::gemvseg::occupancy(built.registers, built.shared_bytes, 256);
                    let (sblocks, swarps, rounds, wpr) = fmaloop::trace_layout(&shape);
                    let label = name(format!("THE CHAMPION, the 4-chain FMA loop (fmaloop), 8192 x 8192 threads, 1024 rounds of 16{}: {} registers, {} instructions, computed occupancy {bl} blocks = {wa} of 48 warps an SM", if traced { format!(", WITH THE ROUND TRACE ({sblocks} blocks x {swarps} warps recorded, {rounds} rounds, {wpr} readings a round)") } else { String::new() }, built.registers, built.words.len() / 4));
                    let want = fmaloop::expected(&shape, &fma);
                    let checker = |deep: bool| -> Check {
                        let ch = checked.clone();
                        Box::new(move |read| {
                            let bad: Vec<String> = ch.iter().filter_map(|t| match read(c_at + 4 * t) { Ok(got) if got == want => None, Ok(got) => Some(format!("thread {t} stored {got:#010x}, the processor gets {want:#010x}")), Err(e) => Some(e) }).collect();
                            let mut text = String::new();
                            if deep && bad.is_empty() {
                                let names = ["FFMA block (16 multiply-adds)", "LOOP OVERHEAD (counter, compare, branch; the trace's pointer step)"];
                                let mut per: Vec<Vec<u64>> = vec![Vec::new(); 2];
                                let mut round_total = vec![(0u64, 0u64); rounds as usize];
                                let mut bad_reads = 0u64;
                                for w in 0..(sblocks * swarps) as u64 {
                                    let mut r: Vec<u32> = Vec::with_capacity((rounds * wpr) as usize);
                                    for k in 0..(rounds * wpr) as u64 {
                                        r.push(read(trace_at + 4 * (w * (rounds * wpr) as u64 + k))?);
                                    }
                                    for kr in 0..rounds as usize {
                                        let f = diff(r[2 * kr], r[2 * kr + 1]);
                                        let o = if kr + 1 < rounds as usize { diff(r[2 * kr + 1], r[2 * kr + 2]) } else { Some(0) };
                                        match (f, o) {
                                            (Some(f), Some(o)) => {
                                                per[0].push(f);
                                                if kr + 1 < rounds as usize { per[1].push(o); }
                                                round_total[kr].0 += f + o;
                                                round_total[kr].1 += 1;
                                            }
                                            _ => bad_reads += 1,
                                        }
                                    }
                                }
                                let total: u64 = per.iter().map(|v| v.iter().sum::<u64>()).sum();
                                text.push_str(&format!("; TRACE ({} warps x {rounds} rounds = {} iterations read, {bad_reads} with a reading out of order left out; the last round's overhead is not timed)", sblocks * swarps, per[0].len()));
                                for i in 0..2 { text.push_str(&format!("; {}", fmt_stats(names[i], &per[i], total))); }
                                let f_sum: u64 = per[0].iter().sum();
                                text.push_str(&format!("; IN THE FFMA BLOCK {:.3} cycles a multiply-add a warp, all phases {:.3}", f_sum as f64 / (16.0 * per[0].len().max(1) as f64), total as f64 / (16.0 * per[0].len().max(1) as f64)));
                                let mean_r: Vec<f64> = round_total.iter().map(|(s, n)| *s as f64 / (*n).max(1) as f64).collect();
                                let mut order: Vec<usize> = (0..rounds as usize - 1).collect();
                                order.sort_by(|a, b| mean_r[*b].partial_cmp(&mean_r[*a]).unwrap());
                                let mut sorted: Vec<f64> = mean_r[..rounds as usize - 1].to_vec();
                                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                text.push_str(&format!("; the median round takes {:.1} cycles; the slowest rounds: {}", sorted[sorted.len() / 2], order.iter().take(6).map(|k| format!("round {k} {:.1}", mean_r[*k])).collect::<Vec<_>>().join(", ")));
                            }
                            Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 threads checked stored bit for bit the processor's word{text}") } else { bad.join("; ") }))
                        })
                    };
                    let poison: Vec<u64> = checked.iter().map(|t| c_at + 4 * t).collect();
                    let verify = name(format!("verify: {label}"));
                    let b3 = (built.words, built.registers, built.shared_bytes);
                    tries.push(Try { what: verify, program: b3.0.clone(), registers: b3.1, grid: [d / 16, d / 16, 1], block: [16, 16, 1], expects: Vec::new(), arrays: false, floats: None, timed: None, poison: poison.clone(), check: Some(checker(false)), shared: b3.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                    tries.push(Try { what: label, program: b3.0, registers: b3.1, grid: [d / 16, d / 16, 1], block: [16, 16, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(fmaloop::operations(&shape)), poison, check: Some(checker(traced)), shared: b3.2, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
                }
                continue;
            }
            if sniper_split {
                // SNIPER-SPLIT (only with --sniper-split; scripts/sniper_split.ps1).
                let (stats_at, stats_va) = f_placed[3];
                let expected = expect(four, 1)?;
                let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * d as u64 + col as u64)).collect();
                // (banks, reuse, pinned scoreboards, timed), all on run 54's kernel (split columns, interleaved loads): each fix added in turn; each untimed, then timed.
                // With --sniper-body (scripts/sniper_body.ps1): all three fixes, the group loop's body 1, 2 or 4 steps (64, 128, 256 multiply-adds), the registers held at the 8-step kernel's count, untimed.
                let variants: Vec<(u32, bool, bool, bool, bool)> = if ccommander { vec![(8, true, true, true, false)] } else if sniper_body { [1u32, 2, 4].iter().map(|&g| (g, true, true, true, false)).collect() } else { [false, true].iter().flat_map(|&t| [(8, false, false, false, t), (8, true, false, false, t), (8, true, true, false, t), (8, true, true, true, t)]).collect() };
                let floor_cfg = vi0_arch::snipermm::Config { tile: tilemm::Tile { rows: 8, cols: 8 }, threads: [8, 16], depth: 16, group: 8, stages: 2, pad: 4, timed: None, split: true, interleave: true, banks: true, reuse: true, pin: true, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None };
                let floor = if sniper_body { vi0_arch::snipermm::build(&mats, &floor_cfg).map_err(|e| te("the Sniper Gun", e.to_string()))?.registers } else { 0 };
                for (group, banks, reuse, pin, timed) in variants {
                    let (split, interleave) = (true, true);
                    let cfg = vi0_arch::snipermm::Config { tile: tilemm::Tile { rows: 8, cols: 8 }, threads: if ccommander { [16, 16] } else { [8, 16] }, depth: 16, group, stages: 2, pad: 4, timed: if timed { Some(stats_va) } else { None }, split, interleave, banks, reuse, pin, free_ldg: ccommander, stay: ccommander, stores: ccommander, raster: if ccommander { 8 } else { 0 }, shift_a: ccommander, ports: ccommander, stay_all: ccommander, weak: ccommander, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: floor, trace: None };
                    let built = vi0_arch::snipermm::build(&mats, &cfg).map_err(|e| te("the Sniper Gun", e.to_string()))?;
                    let (g, b) = vi0_arch::snipermm::grid(&mats, &cfg).map_err(|e| te("the Sniper Gun's grid", e.to_string()))?;
                    let (bl, wa) = vi0_arch::gemvseg::occupancy(built.registers, built.shared_bytes, b[0]);
                    let body = if sniper_body { format!(", LOOP BODY {} STEPS = {} FFMA ({} instructions a lap, {} laps a tile; registers held at {floor})", group, 64 * group, built.group_instructions, 16 / group) } else { String::new() };
                    let label = name(format!("{}(tile 8 x 8, {} threads, depth 16, groups of {group}, 2 stages, pad 4){body}{}{}{}: {} registers, {} bytes of shared memory, computed occupancy {bl} blocks = {wa} of 48 warps an SM", if ccommander { "CCOMMANDER (snipermm: run 55's Sniper Gun + FREE VRAM LOADS + STAY + B AS STS.128 + BLOCKS IN GROUPS OF 8 ROWS + A SHIFTED + PORTS (SWIRL, B REUSE) + STAY EVERYWHERE + WEAK GLOBAL ACCESSES) " } else { "SNIPER GUN (snipermm), run 54's kernel " }, if ccommander { "16 x 16 (BLOCK TILE 128 x 128)" } else { "8 x 16" }, if split { ", SPLIT COLUMNS" } else { ", columns as in run 53" }, if interleave { format!(", INTERLEAVED LOADS{}{}{}", if banks { ", BANKS" } else { "" }, if reuse { ", REUSE" } else { "" }, if pin { ", PINNED SCOREBOARDS" } else { "" }) } else { String::new() }, if timed { ", WITH STAGE TIMING" } else { "" }, built.registers, built.shared_bytes));
                    let (exp, pl, blocks, warps) = (expected.clone(), places.clone(), g[0] as u64, wa);
                    let checker = move || -> Check {
                        let (exp, pl) = (exp.clone(), pl.clone());
                        Box::new(move |read| {
                            let mut bad = Vec::new();
                            for (&(row, col), bits) in pl.iter().zip(&exp) {
                                let got = read(c_at + 4 * (row as u64 * d as u64 + col as u64))?;
                                if got != *bits {
                                    bad.push(format!("C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                                }
                            }
                            let mut stages = String::new();
                            if timed {
                                let names = ["setup", "VRAM LOADS ASKED", "SHARED-MEMORY READS", "FMA (firing)", "SHARED STORES (VRAM wait lands here)", "BARRIERS", "stores"];
                                let read_blocks = blocks.min(256);
                                let step = (blocks / read_blocks).max(1);
                                let mut sums = [0u64; 7];
                                for q in 0..read_blocks {
                                    for st in 0..7u64 {
                                        sums[st as usize] += read(stats_at + 4 * (7 * (q * step) + st))? as u64;
                                    }
                                }
                                let all: u64 = sums.iter().sum::<u64>().max(1);
                                stages = format!("; STAGES (cycles of thread 0 of {read_blocks} blocks, mean a thread): {}; FIRING {:.2} %, WAITING (all else) {:.2} %", (0..7).map(|i| format!("{} {:.0} ({:.2} %)", names[i], sums[i] as f64 / read_blocks as f64, 100.0 * sums[i] as f64 / all as f64)).collect::<Vec<_>>().join(", "), 100.0 * sums[3] as f64 / all as f64, 100.0 * (all - sums[3]) as f64 / all as f64);
                                // A thread's multiply-adds: 64 a step, d steps.
                                let per_fma = sums[3] as f64 / read_blocks as f64 / (64.0 * d as f64);
                                stages.push_str(&format!("; in the FMA stage {per_fma:.3} cycles a multiply-add a thread, so {:.3} warp multiply-adds an SM a cycle with the {warps} warps computed (at most 4: {:.1} %)", warps as f64 / per_fma, 25.0 * warps as f64 / per_fma));
                            }
                            Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 elements checked are bit for bit the processor's{stages}") } else { bad.join("; ") }))
                        })
                    };
                    let verify = name(format!("verify: {label}"));
                    let b3 = (built.words, built.registers, built.shared_bytes);
                    tries.push(Try { what: verify, program: b3.0.clone(), registers: b3.1, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: poison.clone(), check: Some(checker()), shared: b3.2, sustain: None, barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                    tries.push(Try { what: label, program: b3.0, registers: b3.1, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations), poison: poison.clone(), check: Some(checker()), shared: b3.2, sustain: Some(SUSTAIN), barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
                }
                continue;
            }
            if sniper {
                // THE SNIPER GUN (only with --sniper; scripts/sniper.ps1).
                const SWEEP: usize = 12;
                let (stats_at, stats_va) = f_placed[3];
                let expected = expect(four, 1)?;
                let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * d as u64 + col as u64)).collect();
                let checker = |timed: bool, blocks: u64| -> Check {
                    let (exp, pl) = (expected.clone(), places.clone());
                    Box::new(move |read| {
                        let mut bad = Vec::new();
                        for (&(row, col), bits) in pl.iter().zip(&exp) {
                            let got = read(c_at + 4 * (row as u64 * d as u64 + col as u64))?;
                            if got != *bits {
                                bad.push(format!("C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                            }
                        }
                        let mut stages = String::new();
                        if timed {
                            let names = ["setup", "VRAM LOADS ASKED", "SHARED-MEMORY READS", "FMA (firing)", "SHARED STORES (VRAM wait lands here)", "BARRIERS", "stores"];
                            let read_blocks = blocks.min(256);
                            let step = (blocks / read_blocks).max(1);
                            let mut sums = [0u64; 7];
                            for q in 0..read_blocks {
                                for st in 0..7u64 {
                                    sums[st as usize] += read(stats_at + 4 * (7 * (q * step) + st))? as u64;
                                }
                            }
                            let all: u64 = sums.iter().sum::<u64>().max(1);
                            stages = format!("; STAGES (cycles of thread 0 of {read_blocks} blocks, mean a thread): {}; FIRING {:.2} %, WAITING (all else) {:.2} %", (0..7).map(|i| format!("{} {:.0} ({:.2} %)", names[i], sums[i] as f64 / read_blocks as f64, 100.0 * sums[i] as f64 / all as f64)).collect::<Vec<_>>().join(", "), 100.0 * sums[3] as f64 / all as f64, 100.0 * (all - sums[3]) as f64 / all as f64);
                        }
                        Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 elements checked are bit for bit the processor's{stages}") } else { format!("{} of 64 elements checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                    })
                };
                let mut choose: Vec<Candidate> = Vec::new();
                let mut choose_timed: Vec<Candidate> = Vec::new();
                for cfg in vi0_arch::snipermm::settings() {
                    let built = vi0_arch::snipermm::build(&mats, &cfg).map_err(|e| te("the Sniper Gun", e.to_string()))?;
                    let timed_built = vi0_arch::snipermm::build(&mats, &vi0_arch::snipermm::Config { timed: Some(stats_va), ..cfg }).map_err(|e| te("the timed Sniper Gun", e.to_string()))?;
                    let (g, b) = vi0_arch::snipermm::grid(&mats, &cfg).map_err(|e| te("the Sniper Gun's grid", e.to_string()))?;
                    let (bl, wa) = vi0_arch::gemvseg::occupancy(built.registers, built.shared_bytes, b[0]);
                    let label = name(format!("SNIPER setting: tile {} x {}, threads {} x {} (a block of C of {} x {}), depth {}, groups of {}, {} stages, pad {}: {} registers, {} bytes of shared memory, computed occupancy {bl} blocks = {wa} of 48 warps an SM", cfg.tile.rows, cfg.tile.cols, cfg.threads[0], cfg.threads[1], cfg.threads[1] * cfg.tile.rows as u32, cfg.threads[0] * cfg.tile.cols as u32, cfg.depth, cfg.group, cfg.stages, cfg.pad, built.registers, built.shared_bytes));
                    tries.push(Try { what: label, program: built.words.clone(), registers: built.registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations * SWEEP as u64), poison: poison.clone(), check: Some(checker(false, g[0] as u64)), shared: built.shared_bytes, sustain: None, barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: true, more: vec![built.words.clone(); SWEEP - 1] });
                    choose.push(Candidate { measured_by: label, programs: vec![built.words.clone(); 8], registers: built.registers, grid: g, block: b, shared: built.shared_bytes, check: checker(false, g[0] as u64), barriers: 1, rezero: Vec::new() });
                    choose_timed.push(Candidate { measured_by: label, programs: vec![timed_built.words.clone(); 8], registers: timed_built.registers, grid: g, block: b, shared: timed_built.shared_bytes, check: checker(true, g[0] as u64), barriers: 1, rezero: Vec::new() });
                }
                tries.push(Try { what: "SNIPER GUN 8192 x 8192 x 8192, the best setting", program: Vec::new(), registers: 0, grid: [1, 1, 1], block: [1, 1, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations), poison: poison.clone(), check: None, shared: 0, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: None, effective: None, seconds: None, choose, stamps: true, more: Vec::new() });
                tries.push(Try { what: "SNIPER GUN 8192 x 8192 x 8192, the best setting, WITH STAGE TIMING", program: Vec::new(), registers: 0, grid: [1, 1, 1], block: [1, 1, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations), poison, check: None, shared: 0, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: None, effective: None, seconds: None, choose: choose_timed, stamps: true, more: Vec::new() });
                if !scout {
                    continue;
                }
            }
            if scout {
                // SCOUT (only with --scout; scripts/scout.ps1). The stage sums of thread 0 of the
                // blocks go to the 4096 set's plain-W region: the loop's from 8 MiB on.
                let (stats_at, stats_va) = f_placed[2];
                let loop_stats = 8u64 << 20;
                let report = move |read: &mut dyn FnMut(u64) -> R<u32>, base: u64, words_a_block: u64, blocks: u64, names: &[&str]| -> R<String> {
                    let k = names.len() as u64;
                    let read_blocks = blocks.min(256);
                    let step = (blocks / read_blocks).max(1);
                    let mut sums = vec![0u64; k as usize];
                    for q in 0..read_blocks {
                        for st in 0..k {
                            sums[st as usize] += read(base + 4 * (words_a_block * (q * step + 3 % step.max(1)) + st))? as u64;
                        }
                    }
                    let all: u64 = sums.iter().sum::<u64>().max(1);
                    Ok(format!("; STAGES (cycles of thread 0 of {read_blocks} blocks, mean a thread): {}", (0..k as usize).map(|i| format!("{} {:.0} ({:.2} %)", names[i], sums[i] as f64 / read_blocks as f64, 100.0 * sums[i] as f64 / all as f64)).collect::<Vec<_>>().join(", ")))
                };
                // 1. The champion, alone: 8192 x 8192 threads, 16384 multiply-adds each.
                let total = d as u64 * d as u64;
                let mut checked: Vec<u64> = vec![0, 1, 255, 256, total / 2, total - 1];
                let mut seed = 0x9E37_79B9u32;
                while checked.len() < 64 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    checked.push((seed as u64 * 0x1_0001) % total);
                }
                for timed in [false, true] {
                    let shape = fmaloop::Shape { out: c_va, grid: [d / 16, d / 16], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: 1024, mul: 1.0, add: 1.0, tickets: None, timed: if timed { Some(stats_va + loop_stats) } else { None }, trace: None };
                    let built = fmaloop::build(&shape).map_err(|e| te("the champion", e.to_string()))?;
                    let (bl, wa) = vi0_arch::gemvseg::occupancy(built.registers, built.shared_bytes, 256);
                    let label = name(format!("SCOUT: the champion, the 4-chain FMA loop (fmaloop), 8192 x 8192 threads{}: {} registers, computed occupancy {bl} blocks = {wa} of 48 warps an SM", if timed { ", WITH STAGE TIMING" } else { "" }, built.registers));
                    let want = fmaloop::expected(&shape, &fma);
                    let (ch, blocks) = (checked.clone(), (d as u64 / 16) * (d as u64 / 16));
                    let checker = move || -> Check {
                        let ch = ch.clone();
                        Box::new(move |read| {
                            let bad: Vec<String> = ch.iter().filter_map(|t| match read(c_at + 4 * t) { Ok(got) if got == want => None, Ok(got) => Some(format!("thread {t} stored {got:#010x}, the processor gets {want:#010x}")), Err(e) => Some(e) }).collect();
                            let stages = if timed { report(read, stats_at + loop_stats, 4, blocks, &["setup", "FMA LOOP (firing)", "chains summed", "store"])? } else { String::new() };
                            Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 threads checked stored bit for bit the processor's word{stages}") } else { bad.join("; ") }))
                        })
                    };
                    let poison: Vec<u64> = checked.iter().map(|t| c_at + 4 * t).collect();
                    let verify = name(format!("verify: {label}"));
                    let b3 = (built.words, built.registers, built.shared_bytes);
                    tries.push(Try { what: verify, program: b3.0.clone(), registers: b3.1, grid: [d / 16, d / 16, 1], block: [16, 16, 1], expects: Vec::new(), arrays: false, floats: None, timed: None, poison: poison.clone(), check: Some(checker()), shared: b3.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                    tries.push(Try { what: label, program: b3.0, registers: b3.1, grid: [d / 16, d / 16, 1], block: [16, 16, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(fmaloop::operations(&shape)), poison, check: Some(checker()), shared: b3.2, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
                }
                // 2. The product on the champion (champmm), run 48's best setting.
                let expected = expect(four, 1)?;
                for timed in [false, true] {
                    let cfg = vi0_arch::champmm::Config { tile: tilemm::Tile { rows: 4, cols: 4 }, threads: [16, 16], depth: 16, group: 8, timed: if timed { Some(stats_va) } else { None }, tickets: None };
                    let built = vi0_arch::champmm::build(&mats, &cfg).map_err(|e| te("champmm", e.to_string()))?;
                    let (g, b) = vi0_arch::champmm::grid(&mats, &cfg).map_err(|e| te("champmm's grid", e.to_string()))?;
                    let (bl, wa) = vi0_arch::gemvseg::occupancy(built.registers, built.shared_bytes, 256);
                    let label = name(format!("SCOUT: champmm (the product on the champion loop), 8192 x 8192 x 8192, tile 4 x 4, 16 x 16 threads, depth 16, groups of 8{}: {} registers, {} bytes of shared memory, computed occupancy {bl} blocks = {wa} of 48 warps an SM", if timed { ", WITH STAGE TIMING" } else { "" }, built.registers, built.shared_bytes));
                    let (exp, pl, blocks) = (expected.clone(), places.clone(), g[0] as u64);
                    let checker = move || -> Check {
                        let (exp, pl) = (exp.clone(), pl.clone());
                        Box::new(move |read| {
                            let mut bad = Vec::new();
                            for (&(row, col), bits) in pl.iter().zip(&exp) {
                                let got = read(c_at + 4 * (row as u64 * d as u64 + col as u64))?;
                                if got != *bits {
                                    bad.push(format!("C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                                }
                            }
                            let stages = if timed { report(read, stats_at, 7, blocks, &["setup", "VRAM LOADS ASKED", "SHARED-MEMORY READS", "FMA (firing)", "SHARED STORES (VRAM wait lands here)", "BARRIERS", "stores"])? } else { String::new() };
                            Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 elements checked are bit for bit the processor's{stages}") } else { bad.join("; ") }))
                        })
                    };
                    let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * d as u64 + col as u64)).collect();
                    let verify = name(format!("verify: {label}"));
                    let b3 = (built.words, built.registers, built.shared_bytes);
                    tries.push(Try { what: verify, program: b3.0.clone(), registers: b3.1, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: poison.clone(), check: Some(checker()), shared: b3.2, sustain: None, barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
                    tries.push(Try { what: label, program: b3.0, registers: b3.1, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations), poison, check: Some(checker()), shared: b3.2, sustain: Some(SUSTAIN), barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
                }
                continue;
            }
            if light {
                // LIGHTNING (only with --lightning; scripts/lightning.ps1). The autotuner: every
                // setting below is launched 12 times with one doorbell and its result compared
                // with the processor (64 elements); the fastest setting whose result was right is
                // then measured the way bench_stable measures: 70 s without a pause, the first
                // 10 s left out, a clock probe before and after. A setting: the worker's tile, the
                // workers and fetchers of a block, the depth of a shared tile, and whether blocks
                // are launched one for each block of C or stay alive and take blocks of C from a
                // work queue (then 184 or 368 blocks: 4 or 8 for each of the 46 SMs).
                use vi0_arch::lightmm;
                const SWEEP: usize = 12;
                const KEPT: usize = 8;
                // The queues' counters: the first page of the 4096 set's X region, which this run does not use otherwise.
                let (counters_at, counters_va) = f_placed[1];
                window.write(&mut io, counters_at, &vec![0u8; 4096]).map_err(|e| format!("step {n}: the queues' counters: {e}"))?;
                let mut next_counter = 0u64;
                let mut counter = || -> R<(u64, u64)> {
                    if next_counter >= 1024 {
                        return Err(format!("step {n}: more than 1024 queue counters"));
                    }
                    next_counter += 1;
                    Ok((counters_at + 4 * (next_counter - 1), counters_va + 4 * (next_counter - 1)))
                };
                // With gladiator weights W is the 2-bit reading of the bags; else the floats decoded from their 4-bit reading.
                let expected = if champ_tickets { expect(two, 1)? } else { expect(four, 1)? };
                let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * d as u64 + col as u64)).collect();
                let checker = |expected: Vec<u32>, places: Vec<(u32, u32)>| -> Check {
                    Box::new(move |read| {
                        let mut bad = Vec::new();
                        for (&(row, col), bits) in places.iter().zip(&expected) {
                            let got = read(c_at + 4 * (row as u64 * d as u64 + col as u64))?;
                            if got != *bits {
                                bad.push(format!("C[{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                            }
                        }
                        Ok((bad.is_empty(), if bad.is_empty() { "64 of 64 elements checked are bit for bit the processor's".to_string() } else { format!("{} of 64 elements checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                    })
                };
                let mut choose: Vec<Candidate> = Vec::new();
                // With --matmul20: block tiles of 128 x 128 and 128 x 64 elements of C, register tiles 8 x 8, 8 x 4 and 4 x 4, K-steps 8 and 16, 32 or 64 fetchers; no work queue.
                // With --champmm: `vi0_arch::champmm_settings()`; the fourth number is then the group, not fetchers.
                let settings: Vec<(u8, u8, [u32; 2], u32, u32)> = if champ_tickets {
                    // (rows, cols, threads, group, depth): blocks of 256 threads and a depth of 16, as the tickets need.
                    vec![(4, 4, [16, 16], 8, 16), (8, 8, [16, 16], 8, 16), (8, 4, [16, 16], 8, 16), (4, 8, [16, 16], 8, 16)]
                } else if champ {
                    vi0_arch::champmm_settings().iter().map(|&(rows, cols, threads, depth, group)| (rows, cols, threads, group, depth)).collect()
                } else if matmul20 {
                    vec![(8, 8, [16, 16], 32, 16), (8, 8, [16, 16], 64, 16), (8, 8, [16, 16], 32, 8), (8, 8, [8, 16], 32, 16), (8, 8, [8, 16], 32, 8), (8, 4, [16, 16], 32, 16), (4, 4, [16, 16], 32, 16), (8, 8, [16, 8], 32, 16)]
                } else {
                    vec![(8u8, 8u8, [8u32, 8u32], 32u32, 16u32), (8, 8, [8, 4], 32, 16), (4, 4, [16, 8], 32, 16), (8, 8, [8, 8], 32, 32), (8, 4, [16, 8], 64, 16), (8, 8, [16, 8], 32, 16)]
                };
                let queues: Vec<u32> = if matmul20 || champ { vec![0] } else { vec![0, 184, 368] };
                for (rows, cols, workers, fetchers, depth) in settings {
                    for persistent in queues.iter().copied() {
                        let tile = tilemm::Tile { rows, cols };
                        let label = name(format!("{} setting: tile {rows} x {cols}, {} {} x {} (a block of C of {} x {}), {fetchers} {}, depth {depth}, {}", if champ_tickets { "CHAMPMM + GLADIATOR (2-bit tickets, every weight opened once a block)" } else if champ { "CHAMPMM (the product on the champion loop)" } else if matmul20 { "MATMUL20 (lightmm, wide)" } else { "LIGHTNING" }, if champ { "threads" } else { "workers" }, workers[0], workers[1], workers[1] * rows as u32, workers[0] * cols as u32, if champ { "steps a group" } else { "fetchers" }, if persistent == 0 { "a block for each block of C".to_string() } else { format!("{persistent} persistent blocks on a work queue") }));
                        // The kernels of the sweep and the ones kept for the long run: with a queue each has a counter of its own.
                        let mut programs: Vec<Vec<u32>> = Vec::new();
                        let mut zeroed: Vec<u64> = Vec::new();
                        let mut shape: Option<(u32, u32, [u32; 3], [u32; 3])> = None;
                        for q in 0..SWEEP + KEPT {
                            let queue = if persistent == 0 { None } else { Some(counter()?) };
                            if persistent == 0 && q > 0 {
                                programs.push(programs[0].clone());
                                continue;
                            }
                            if champ {
                                let cb = bags::codebook_uniform(-1.0, 1.0, 4);
                                let tickets = if champ_tickets { Some(vi0_arch::champmm::Tickets { w: bags_va, codebook: [cb[0], cb[1], cb[2], cb[3]] }) } else { None };
                                let cfg = vi0_arch::champmm::Config { tile, threads: workers, depth, group: fetchers, timed: None, tickets };
                                let built = vi0_arch::champmm::build(&mats, &cfg).map_err(|e| te("the product on the champion loop", e.to_string()))?;
                                let (g, b) = vi0_arch::champmm::grid(&mats, &cfg).map_err(|e| te("the product's grid", e.to_string()))?;
                                shape = Some((built.registers, built.shared_bytes, g, b));
                                programs.push(built.words);
                                continue;
                            }
                            let cfg = lightmm::Config { tile, workers, fetchers, depth, queue: queue.map(|c| c.1), wide: matmul20 };
                            let built = lightmm::build(&mats, &cfg).map_err(|e| te("the Lightning product", e.to_string()))?;
                            let (g, b) = lightmm::grid(&mats, &cfg, persistent.max(1)).map_err(|e| te("the Lightning product's grid", e.to_string()))?;
                            shape = Some((built.registers, built.shared_bytes, g, b));
                            programs.push(built.words);
                            if q >= SWEEP {
                                if let Some(c) = queue {
                                    zeroed.push(c.0);
                                }
                            }
                        }
                        let (registers, shared, g, b) = shape.ok_or(format!("step {n}: no Lightning kernel was built"))?;
                        tries.push(Try { what: label, program: programs[0].clone(), registers, grid: g, block: b, expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations * SWEEP as u64), poison: poison.clone(), check: Some(checker(expected.clone(), places.clone())), shared, sustain: None, barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: true, more: programs[1..SWEEP].to_vec() });
                        choose.push(Candidate { measured_by: label, programs: programs[SWEEP..].to_vec(), registers, grid: g, block: b, shared, check: checker(expected.clone(), places.clone()), barriers: 1, rezero: zeroed });
                    }
                }
                tries.push(Try { what: if champ_tickets { "CHAMPMM + GLADIATOR (2-bit tickets, every weight opened once a block) 8192 x 8192 x 8192, the best setting" } else if champ { "CHAMPMM (the product on the champion loop) 8192 x 8192 x 8192, the best setting" } else if matmul20 { "MATMUL20 (lightmm, wide) 8192 x 8192 x 8192, the best setting" } else { "LIGHTNING matmul 8192, the best setting" }, program: Vec::new(), registers: 0, grid: [1, 1, 1], block: [1, 1, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(matmul_operations), poison, check: None, shared: 0, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: None, effective: None, seconds: None, choose, stamps: true, more: Vec::new() });
                continue;
            }
            let (one_chain, four_chains, ticketed) = (loop_shape(1, None), loop_shape(4, None), loop_shape(1, Some(loop_tickets)));
            let l_grid = [d / 16, d / 16, 1];
            let l_block = [16u32, 16, 1];
            // (label, the kernel, grid, block, operations a launch, the 64 expected words, gladiator?)
            let plain = fpkernels::matmul(&mats, [32, 8]).map_err(|e| te("the plain product", e.to_string()))?;
            let tuned = fpmatmul::build(&mats, [16, 16], &fpmatmul::Tuning { sched: Sched::Timed, accumulators: 4 }).map_err(|e| te("the tuned product", e.to_string()))?;
            let mut tiled: Vec<(String, (Vec<u32>, u32, u32), [u32; 3], [u32; 3], u64, Vec<u32>, bool)> = Vec::new();
            if lightning {
                let tuned = fpmatmul::build(&mats, [16, 16], &fpmatmul::Tuning { sched: Sched::Timed, accumulators: 4 }).map_err(|e| te("the tuned product", e.to_string()))?;
                if !lightning_one {
                tiled.push((format!("TUNED float matmul {d} (one element a thread; the product to beat)"), (tuned.words, tuned.registers, 0), t_grid, t_block, matmul_operations, expect(four, 4)?, false));
                }
                let one_accumulator = expect(four, 1)?;
                for (rows, cols, block) in [(1u8, 4u8, [16u32, 16u32]), (4, 4, [16, 16]), (8, 4, [16, 16]), (8, 8, [16, 16]), (8, 8, [8, 8])] {
                    if lightning_one && (rows, cols, block) != (8, 8, [16, 16]) {
                        continue;
                    }
                    let tile = tilemm::Tile { rows, cols };
                    let k = tilemm::build(&mats, tile, block, Sched::Timed).map_err(|e| te("the tiled product", e.to_string()))?;
                    let (g, b) = tilemm::grid(&mats, tile, block).map_err(|e| te("the tiled product's grid", e.to_string()))?;
                    tiled.push((format!("LIGHTNING 1: tiled float matmul {d}, tile {rows} x {cols} a thread, blocks {} x {} ({} loads for {} multiply-adds a step)", block[0], block[1], tilemm::step_loads(tile), rows as u32 * cols as u32), (k.words, k.registers, 0), g, b, tilemm::operations(&mats), one_accumulator.clone(), false));
                }
            }
            let kernels: Vec<(String, (Vec<u32>, u32, u32), [u32; 3], [u32; 3], u64, Vec<u32>, bool)> = if lightning { tiled } else { vec![
                (format!("PLAIN float matmul {d} (blocks 32 x 8)"), (plain.words, plain.registers, 0), m_grid, m_block_a, matmul_operations, expect(four, 1)?, false),
                (format!("TUNED float matmul {d} (4 accumulators, 16 x 16)"), (tuned.words, tuned.registers, 0), t_grid, t_block, matmul_operations, expect(four, 4)?, false),
                (format!("GLADIATOR matmul {d}, 2-bit tickets on tuned"), gladiator(two)?, t_grid, t_block, matmul_operations, expect(two, 4)?, true),
                (format!("GLADIATOR matmul {d}, 4-bit tickets on tuned"), gladiator(four)?, t_grid, t_block, matmul_operations, expect(four, 4)?, true),
                (format!("FMA loop on registers, 1 chain, {d} x {d} threads"), looped(&one_chain)?, l_grid, l_block, fmaloop::operations(&one_chain), vec![fmaloop::expected(&one_chain, &fma); 64], false),
                (format!("FMA loop on registers, 4 chains, {d} x {d} threads"), looped(&four_chains)?, l_grid, l_block, fmaloop::operations(&four_chains), vec![fmaloop::expected(&four_chains, &fma); 64], false),
                (format!("FMA loop + tickets (GLADIATOR), 1 chain, {d} x {d} threads"), looped(&ticketed)?, l_grid, l_block, fmaloop::operations(&ticketed), vec![fmaloop::expected(&ticketed, &fma); 64], true),
            ] };
            for (label, built, grid, block, operations, expected, is_gladiator) in kernels {
                let poison: Vec<u64> = places.iter().map(|&(row, col)| c_at + 4 * (row as u64 * d as u64 + col as u64)).collect();
                let checker = |expected: Vec<u32>, places: Vec<(u32, u32)>| -> Check {
                    Box::new(move |read| {
                        let mut bad = Vec::new();
                        for (&(row, col), bits) in places.iter().zip(&expected) {
                            let got = read(c_at + 4 * (row as u64 * d as u64 + col as u64))?;
                            if got != *bits {
                                bad.push(format!("word [{row}][{col}] reads {got:#010x}, the processor gets {bits:#010x}"));
                            }
                        }
                        Ok((bad.is_empty(), if bad.is_empty() { "64 of 64 words checked are bit for bit the processor's".to_string() } else { format!("{} of 64 words checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                    })
                };
                let verify = name(format!("verify: {label}"));
                let into: &mut Vec<Try> = if label.starts_with("FMA loop + tickets") { &mut last } else { &mut tries };
                into.push(plain_try(verify, built.clone(), grid, block, poison.clone(), checker(expected.clone(), places.clone())));
                into.push(Try { what: name(label), program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(operations), poison, check: Some(checker(expected, places.clone())), shared: built.2, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: if is_gladiator { Some(1.0) } else { None }, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
            }
        }
        tries.append(&mut last);
    }

    // BENCH_FED (only with --bench-fed; scripts/bench_fed.ps1): the gladiators on top of the
    // 4-chain multiply-add loop (`fedloop`), measured exactly as bench_stable measures: one
    // launch compared with the processor first, then 70 s without a pause, the first 10 s left
    // out, a clock probe before and after. 8192 x 8192 threads, 16384 multiply-adds a thread in
    // every kernel. The rows: the 4-chain loop alone (bench_stable's kernel, unchanged); the
    // loop fed by 2-bit, 4-bit and 8-bit tickets, each weight used 64 times, the next bag asked
    // for ahead; 4-bit with each weight used 16 and 256 times; 4-bit without asking ahead.
    if fed {
        use vi0_arch::fedloop;
        use vi0_arch::fmaloop;
        use vi0_arch::ticketbase::{self, WordRule};
        const D: u32 = 8192;
        const SUSTAIN: f64 = 70.0;
        const PER_THREAD: u32 = 16384;
        let (bags_at, bags_va) = f_placed[0];
        let (c_at, c_va) = f_placed[9];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let plain_try = |what: &'static str, built: (Vec<u32>, u32, u32), grid: [u32; 3], block: [u32; 3], poison: Vec<u64>, check: Check| Try { what, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison, check: Some(check), shared: built.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() };
        let mut probe_number = 0u64;
        let mut clock_probe = || -> R<(Vec<u32>, u64)> {
            let at = 0x200 + 8 * probe_number;
            probe_number += 1;
            let cs2r: sm70::Inst = [0x805 | 7 << 12 | 4 << 16, 0, 0x50 << 8 | 1 << 16, sm70::nop()[3]];
            let lines = vec![
                (sm70::mov_imm(0, result_va as u32).map_err(e)?, Kind::Fixed),
                (sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?, Kind::Fixed),
                (cs2r, Kind::Fixed),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 4, at as i32).map_err(e)?, Kind::Store),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 5, at as i32 + 4).map_err(e)?, Kind::Store),
                (sm70::exit(), Kind::Exit),
            ];
            Ok((scheduled(&lines)?, at))
        };
        // The bags: 128 MiB of words by a rule, 2^23 bags.
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try("fed: the bags made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, Vec::new(), check));
        }
        // The 64 threads checked.
        let total = D as u64 * D as u64;
        let mut checked: Vec<u64> = vec![0, 1, 255, 256, total / 2, total - 1];
        let mut seed = 0x9E37_79B9u32;
        while checked.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            checked.push((seed as u64 * 0x1_0001) % total);
        }
        let (grid, block) = ([D / 16, D / 16, 1], [16u32, 16, 1]);
        let alone = fmaloop::Shape { out: c_va, grid: [D / 16, D / 16], block: [16, 16], chains: 4, per_round: 16, registers_floor: 0, rounds: PER_THREAD / fmaloop::PER_ROUND, mul: 1.0, add: 1.0, tickets: None, timed: None, trace: None };
        let alone_built = fmaloop::build(&alone).map_err(|e| te("the multiply-add loop", e.to_string()))?;
        let mut rows: Vec<(String, (Vec<u32>, u32, u32), u64, Vec<u32>, bool)> = vec![
            ("FMA loop on registers, 4 chains, ALONE (bench_stable's kernel)".to_string(), (alone_built.words, alone_built.registers, alone_built.shared_bytes), fmaloop::operations(&alone), vec![fmaloop::expected(&alone, &fma); 64], false),
        ];
        // (bits, uses of a weight, ask ahead): the one never tried in any form (no asking ahead) is not last, the 8-bit one (256 codebook stores) is.
        if fed_one {
            rows.clear();
        }
        if fed_decode {
            rows.clear();
        }
        if feed_time {
            rows.clear();
        }
        // With --feed-time: (the byte table?, uses); the stage sums of thread 0 of every block go to the first megabytes of the 4096 set's X region.
        let (stats_at, stats_va) = f_placed[1];
        // (the variant, uses): 0 as in run 50 (all 64 weights of the bag in registers, a codebook lookup a ticket),
        // 1 groups of 16 weights (fewer registers), 2 groups of 16 and the nibble table (two tickets a 64-bit lookup, no bank conflict).
        let timed_settings: Vec<(u8, u32)> = if feed_time { vec![(0, 1), (1, 1), (2, 1), (0, 64), (1, 64), (2, 64)] } else { Vec::new() };
        let mut extra: std::collections::HashMap<String, (u8, bool)> = std::collections::HashMap::new();
        let settings: Vec<(u8, u32, bool)> = if feed_time { timed_settings.iter().map(|(_, uses)| (2u8, *uses, true)).collect() } else if fed_decode { vec![(2, 1, true), (4, 1, true), (8, 1, true)] } else { vec![(4u8, 64u32, true), (2, 64, true), (4, 16, true), (4, 256, true), (4, 64, false), (8, 64, true)] };
        let mut moved_of: std::collections::HashMap<String, (u64, u64)> = std::collections::HashMap::new();
        for (si, (bits, uses, prefetch)) in settings.into_iter().enumerate() {
            if fed_one && (bits, uses, prefetch) != (4, 64, true) {
                continue;
            }
            let variant = if feed_time { timed_settings[si].0 } else { 0 };
            let byte_table = false;
            let levels = 1u32 << bits;
            let shape = fedloop::Shape { out: c_va, bags: bags_va, span: 1 << 23, grid: [D / 16, D / 16], block: [16, 16], bits, codebook: (0..levels).map(|v| 1.0 + (v + 1) as f32 / levels as f32 / 1024.0).collect(), tiles: PER_THREAD / uses / fedloop::weights(bits), rounds: uses, add: 1.0, prefetch, fixed_bag: None, lookup: true, byte_table, timed: if feed_time { Some(stats_va) } else { None }, group: if variant >= 1 { 16 } else { 0 }, nibble: variant == 2 };
            let built = fedloop::build(&shape).map_err(|e| te("the fed loop", e.to_string()))?;
            let bag = |i: u32| -> [u32; 4] { [ticketbase::word(&words, 4 * i as u64), ticketbase::word(&words, 4 * i as u64 + 1), ticketbase::word(&words, 4 * i as u64 + 2), ticketbase::word(&words, 4 * i as u64 + 3)] };
            let expected: Vec<u32> = checked.iter().map(|t| fedloop::expected(&shape, *t, &bag, &fma)).collect();
            let label = format!("GLADIATOR {bits}-bit{} feeding the 4-chain FMA loop: each weight used {uses} times, {} ({} instructions to open a tile of {} weights, {} a round; {:.3} bytes of tickets a multiply-add)", if feed_time { match variant { 0 => " as in run 50 (64 weights in registers, a lookup a ticket),", 1 => " GROUPS OF 16 (fewer registers), a lookup a ticket,", _ => " GROUPS OF 16 + THE NIBBLE TABLE (two tickets a lookup, no bank conflict)," } } else { "" }, if prefetch { "next bag asked ahead" } else { "bag asked when needed" }, built.open_instructions, fedloop::weights(bits), built.round_instructions, fedloop::bytes_loaded(&shape) as f64 / (fedloop::operations(&shape) / 2) as f64);
            // The bytes of tickets a launch loads, and what the same weights are as 32-bit floats.
            moved_of.insert(label.clone(), (fedloop::bytes_loaded(&shape), 4 * fedloop::operations(&shape) / 2));
            extra.insert(label.clone(), (built.barriers, feed_time));
            rows.push((label, (built.words, built.registers, built.shared_bytes), fedloop::operations(&shape), expected, true));
        }
        for (label, built, operations, expected, is_gladiator) in rows {
            let poison: Vec<u64> = checked.iter().map(|t| c_at + 4 * t).collect();
            let (barriers, timed_run) = extra.get(&label).copied().unwrap_or((0, false));
            let checker = |expected: Vec<u32>, checked: Vec<u64>| -> Check {
                Box::new(move |read| {
                    let mut bad = Vec::new();
                    for (t, bits) in checked.iter().zip(&expected) {
                        let got = read(c_at + 4 * t)?;
                        if got != *bits {
                            bad.push(format!("thread {t} stored {got:#010x}, the processor gets {bits:#010x}"));
                        }
                    }
                    // With the stage timing: the four sums of thread 0 of 256 blocks spread over the grid, added up.
                    let mut stages = String::new();
                    if timed_run {
                        let mut sums = [0u64; 4];
                        for q in 0..256u64 {
                            let block = q * 1024 + 7;
                            for k in 0..4u64 {
                                sums[k as usize] += read(stats_at + 16 * block + 4 * k)? as u64;
                            }
                        }
                        let all: u64 = sums.iter().sum::<u64>().max(1);
                        stages = format!("; STAGES (cycles of thread 0 of 256 blocks, mean a thread): setup {:.0} ({:.2} %), FEEDING {:.0} ({:.2} %), MULTIPLY-ADDS {:.0} ({:.2} %), store {:.0} ({:.2} %), all {:.0}", sums[0] as f64 / 256.0, 100.0 * sums[0] as f64 / all as f64, sums[1] as f64 / 256.0, 100.0 * sums[1] as f64 / all as f64, sums[2] as f64 / 256.0, 100.0 * sums[2] as f64 / all as f64, sums[3] as f64 / 256.0, 100.0 * sums[3] as f64 / all as f64, all as f64 / 256.0);
                    }
                    Ok((bad.is_empty(), if bad.is_empty() { format!("64 of 64 threads checked stored bit for bit the processor's word{stages}") } else { format!("{} of 64 threads checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                })
            };
            let verify = name(format!("verify: {label}"));
            tries.push(plain_try(verify, built.clone(), grid, block, poison.clone(), checker(expected.clone(), checked.clone())));
            if let Some(t) = tries.last_mut() {
                t.barriers = barriers;
            }
            let as_decode = if fed_decode { moved_of.get(&label).copied() } else { None };
            tries.push(Try { what: name(label), program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(operations), poison, check: Some(checker(expected, checked.clone())), shared: built.2, sustain: Some(SUSTAIN), barriers, rezero: Vec::new(), ring: None, decode: as_decode, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: if is_gladiator { Some(1.0) } else { None }, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
        }
    }

    // DECODE (only with --decode; scripts/decode.ps1): the decode shape, y = W x with W of N x N,
    // N = 4096 and 8192, one thread a row (blocks of 256 rows, 4 accumulators: the settings of the
    // kernels that ran right on the card in runs 31 to 33): W as plain 32-bit floats
    // (`ticketbase::plain`), and as gladiator tickets of 2 and 4 bits (`ticketmv`, the codebook in
    // the block's shared memory) and of 8 bits (`ticketmv8`). Measured as bench_stable measures:
    // one launch compared with the processor first (64 rows), then 70 s without a pause, the first
    // 10 s left out, a clock probe before and after. A product takes well under a millisecond, so
    // 64 launches are kept waiting on the card and their descriptors and marks go round a ring.
    // LOSSLESS-ONE (only with --lossless-one; scripts/lossless_one.ps1): the lossless gladiator
    // alone. W is 8192 x 8192 BF16 weights. Their sign-and-mantissa bytes are words by a rule,
    // made on the card (in trained weights these bits look random); their exponents are drawn on
    // the host from a bell shape around 0 (TEST WEIGHTS, not a model's: the bits a weight that
    // come out say nothing sure about a real model). The host Huffman-codes the exponents and
    // writes the stream, the rows' offsets and the table into the card's memory. One launch is
    // compared with the processor's sum over the UNCOMPRESSED weights (64 rows, every bit), then
    // the kernel is measured as bench_stable measures.
    if lossless_one {
        use vi0_arch::bf16mv;
        use vi0_arch::lossless;
        use vi0_arch::ticketbase::{self, WordRule};
        const D: u32 = 8192;
        const SUSTAIN: f64 = 70.0;
        const BLOCK_X: u32 = 256;
        const ACC: u8 = 4;
        let (plane_at, plane_va) = f_placed[0];
        let (side_at, side_va) = f_placed[1];
        let (stream_at, stream_va) = f_placed[7];
        let (x_at, x_va) = f_placed[8];
        let (y_at, y_va) = f_placed[9];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let x_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let plain_try = |what: &'static str, built: (Vec<u32>, u32, u32), grid: [u32; 3], block: [u32; 3], poison: Vec<u64>, check: Check| Try { what, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison, check: Some(check), shared: built.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() };
        // The weights on the host: byte p of plane word i from the rule, the exponent from a bell shape.
        log.say("  lossless: making 8192 x 8192 test weights on the host and coding their exponents");
        let total = D as usize * D as usize;
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        let mut weights: Vec<u16> = Vec::with_capacity(total);
        for i in 0..total {
            let mut sum = 0f32;
            for _ in 0..12 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                sum += (state >> 40) as f32 / 16_777_216.0;
            }
            let exponent = ((((sum - 6.0) * 0.05).to_bits() >> 23) & 0xFF) as u8;
            let byte = (ticketbase::word(&words, (i / 4) as u64) >> (8 * (i % 4))) as u8;
            weights.push(lossless::join(byte, exponent));
        }
        let packed = lossless::encode(&weights, D, D).map_err(|e| te("coding the weights", e.to_string()))?;
        for i in [0usize, 1, total / 8 + 3, total / 4 - 1] {
            if packed.plane[i] != ticketbase::word(&words, i as u64) {
                return Err(format!("step {n}: the plane's word {i} is {:#010x}, the rule gives {:#010x}", packed.plane[i], ticketbase::word(&words, i as u64)));
            }
        }
        let bits = lossless::bits_per_weight(&packed);
        let stream_bytes = 4 * packed.stream.len() as u64;
        log.say(&format!("  lossless: {bits:.3} bits a weight (8 of sign and mantissa, {:.3} of coded exponent, rows padded to whole words); the stream is {stream_bytes} bytes, the plane {total} bytes; uncompressed BF16 is {} bytes", bits - 8.0, 2 * total));
        // The stream, the offsets and the table written by the host; read back at a few places.
        let table_off = 1u64 << 20;
        let started = Instant::now();
        let bytes_of = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
        for (what, at, data) in [("the offsets", side_at, &packed.row_offsets), ("the table", side_at + table_off, &packed.table), ("the stream", stream_at, &packed.stream)] {
            for (c, piece) in data.chunks(1 << 16).enumerate() {
                window.write(&mut io, at + 4 * ((c as u64) << 16), &bytes_of(piece)).map_err(|e| format!("step {n}: writing {what}: {e}"))?;
            }
            for i in [0usize, data.len() / 2, data.len() - 1] {
                let got = window.read32(&mut io, at + 4 * i as u64).map_err(|e| format!("step {n}: reading {what} back: {e}"))?;
                if got != data[i] {
                    return Err(format!("step {n}: {what}: word {i} reads back {got:#010x}, written {:#010x}", data[i]));
                }
            }
        }
        log.say(&format!("  lossless: the stream, the offsets and the table written into the card's memory in {:.1} s", started.elapsed().as_secs_f64()));
        // The plane, made on the card by the rule.
        {
            let plane_words = (total / 4) as u32;
            let built = ticketbase::fill_words(plane_va, 0, plane_words, &words, 1024).map_err(|e| te("making the plane", e.to_string()))?;
            let (grid, block) = ticketbase::grid(plane_words, 1024).map_err(|e| te("making the plane", e.to_string()))?;
            let probes = [0u64, 1, plane_words as u64 / 2 + 7, plane_words as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(plane_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try("lossless: the sign-and-mantissa plane made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, Vec::new(), check));
        }
        for (first, count) in fpfill::runs(D as u64, &x_rule) {
            let kernel = fpfill::fill(x_va + 4 * first, count, &x_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling x", e.to_string()))?;
            let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te("filling x", e.to_string()))?;
            let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&x_rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try(name(format!("lossless: x filled on the card, elements {first}..{}", first + count as u64)), (kernel.words, kernel.registers, 0), grid, block, Vec::new(), check));
        }
        let x: Vec<f32> = (0..D as u64).map(|j| f32::from_bits(fpfill::value(&x_rule, j))).collect();
        // The 64 rows checked: the processor's sum over the UNCOMPRESSED weights.
        let mut rows: Vec<u32> = vec![0, 1, D / 2, D - 1];
        let mut seed = 0x9E37_79B9u32 ^ D;
        while rows.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            rows.push((seed >> 8) % D);
        }
        let mut expected: Vec<u32> = Vec::new();
        for r in &rows {
            let row = &weights[*r as usize * D as usize..(*r as usize + 1) * D as usize];
            let plain = lossless::row_sum_uncompressed(row, &x, ACC, &fma).map_err(|e| te("the uncompressed row", e.to_string()))?.to_bits();
            let coded = lossless::row_sum(&packed, *r, &x, ACC, &fma).map_err(|e| te("the coded row", e.to_string()))?.to_bits();
            if plain != coded {
                return Err(format!("step {n}: row {r}: the format's own sum {coded:#010x} is not the uncompressed one {plain:#010x}"));
            }
            expected.push(plain);
        }
        let l = bf16mv::Lossless { stream: stream_va, offsets: side_va, table: side_va + table_off, plane: plane_va, x: x_va, y: y_va, m: D, n: D };
        let built = bf16mv::lossless(&l, packed.stream.len() as u32, BLOCK_X, ACC).map_err(|e| te("the lossless product", e.to_string()))?;
        let built = (built.kernel.words, built.kernel.registers, built.shared_bytes);
        let (grid, block) = ticketbase::grid(D, BLOCK_X).map_err(|e| te("the grid", e.to_string()))?;
        let poison: Vec<u64> = rows.iter().map(|r| y_at + 4 * *r as u64).collect();
        let checker = |expected: Vec<u32>, rows: Vec<u32>| -> Check {
            Box::new(move |read| {
                let mut bad = Vec::new();
                for (r, bits) in rows.iter().zip(&expected) {
                    let got = read(y_at + 4 * *r as u64)?;
                    if got != *bits {
                        bad.push(format!("y[{r}] reads {got:#010x}, the uncompressed weights give {bits:#010x}"));
                    }
                }
                Ok((bad.is_empty(), if bad.is_empty() { "BIT-EXACT: 64 of 64 rows checked are bit for bit the processor's sum over the uncompressed BF16 weights".to_string() } else { format!("NOT BIT-EXACT: {} of 64 rows checked differ: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
            })
        };
        let label = name(format!("LOSSLESS 16-bit gladiator (BF16, {bits:.2} bits a weight), 8192 x 8192 times a vector"));
        let verify = name(format!("verify: {label}"));
        let mut probe_number = 0u64;
        let mut clock_probe = || -> R<(Vec<u32>, u64)> {
            let at = 0x200 + 8 * probe_number;
            probe_number += 1;
            let cs2r: sm70::Inst = [0x805 | 7 << 12 | 4 << 16, 0, 0x50 << 8 | 1 << 16, sm70::nop()[3]];
            let lines = vec![
                (sm70::mov_imm(0, result_va as u32).map_err(e)?, Kind::Fixed),
                (sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?, Kind::Fixed),
                (cs2r, Kind::Fixed),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 4, at as i32).map_err(e)?, Kind::Store),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 5, at as i32 + 4).map_err(e)?, Kind::Store),
                (sm70::exit(), Kind::Exit),
            ];
            Ok((scheduled(&lines)?, at))
        };
        tries.push(plain_try(verify, built.clone(), grid, block, poison.clone(), checker(expected.clone(), rows.clone())));
        tries.push(Try { what: label, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(2 * D as u64 * D as u64), poison, check: Some(checker(expected, rows.clone())), shared: built.2, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: Some(8), decode: Some((stream_bytes + total as u64, 2 * total as u64)), probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
    }

    if decode && !lossless_one && !lossless_fix {
        use vi0_arch::bags::{self, Layout};
        use vi0_arch::ticketbase::{self, Product, WordRule};
        use vi0_arch::{ticketmv, ticketmv8};
        const SUSTAIN: f64 = 70.0;
        const BLOCK_X: u32 = 256;
        const ACC: u8 = 4;
        let (bags_at, bags_va) = f_placed[0];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let x_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let plain_try = |what: &'static str, built: (Vec<u32>, u32, u32), grid: [u32; 3], block: [u32; 3], poison: Vec<u64>, check: Check| Try { what, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison, check: Some(check), shared: built.2, sustain: None, barriers: 0, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() };
        let mut probe_number = 0u64;
        let mut clock_probe = || -> R<(Vec<u32>, u64)> {
            let at = 0x200 + 8 * probe_number;
            probe_number += 1;
            let cs2r: sm70::Inst = [0x805 | 7 << 12 | 4 << 16, 0, 0x50 << 8 | 1 << 16, sm70::nop()[3]];
            let lines = vec![
                (sm70::mov_imm(0, result_va as u32).map_err(e)?, Kind::Fixed),
                (sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?, Kind::Fixed),
                (cs2r, Kind::Fixed),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 4, at as i32).map_err(e)?, Kind::Store),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 5, at as i32 + 4).map_err(e)?, Kind::Store),
                (sm70::exit(), Kind::Exit),
            ];
            Ok((scheduled(&lines)?, at))
        };
        let bag_words = (128u64 << 20) / 4;
        {
            let built = ticketbase::fill_words(bags_va, 0, bag_words as u32, &words, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let (grid, block) = ticketbase::grid(bag_words as u32, 1024).map_err(|e| te("making the bags", e.to_string()))?;
            let probes = [0u64, 1, bag_words / 2 + 7, bag_words - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(bags_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            tries.push(plain_try("decode: the bags made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, Vec::new(), check));
        }
        let (four, two) = (Layout { ticket_bits: 4 }, Layout { ticket_bits: 2 });
        for (si, d) in FULL_SIZES.into_iter().enumerate() {
            let at = |k: usize| f_placed[1 + 6 * si + k];
            let ((x_at, x_va), (wp_at, wp_va), (y_at, y_va)) = (at(0), at(1), at(2));
            // x: the first d elements of the size's X region, filled on the card.
            for (first, count) in fpfill::runs(d as u64, &x_rule) {
                let kernel = fpfill::fill(x_va + 4 * first, count, &x_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling x", e.to_string()))?;
                let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te("filling x", e.to_string()))?;
                let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|e| match read(x_at + 4 * e) { Ok(got) if got == fpfill::value(&x_rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
                });
                tries.push(plain_try(name(format!("decode: x of {d} filled on the card, elements {first}..{}", first + count as u64)), (kernel.words, kernel.registers, 0), grid, block, Vec::new(), check));
            }
            let x: Vec<f32> = (0..d as u64).map(|j| f32::from_bits(fpfill::value(&x_rule, j))).collect();
            // The plain W: the 4-bit reading of the bags decoded to floats on the card.
            let cb4 = bags::codebook_uniform(-1.0, 1.0, 16);
            let cb2 = bags::codebook_uniform(-1.0, 1.0, 4);
            let cb8 = bags::codebook_uniform(-1.0, 1.0, 256);
            let row_words = |layout: &Layout| -> R<u32> { bags::row_words(layout, d).map_err(|e| te("the bags", e.to_string())) };
            let (rw4, rw2) = (row_words(&four)?, row_words(&two)?);
            let rw8 = ticketmv8::row_words(d).map_err(|e| te("the 8-bit bags", e.to_string()))?;
            let row_bags = |row: u32, row_words: u32| -> Vec<u32> { (0..row_words as u64).map(|w| ticketbase::word(&words, row as u64 * row_words as u64 + w)).collect() };
            {
                let bag_count = d * (d / 32);
                let built = ticketbase::decode_bags(&four, bags_va, wp_va, bag_count, &cb4, 1024).map_err(|e| te("decoding the bags", e.to_string()))?;
                let (g, b) = ticketbase::grid(bag_count, 1024).map_err(|e| te("decoding the bags", e.to_string()))?;
                let total = d as u64 * d as u64;
                let cb = cb4.clone();
                let probes: Vec<(u64, u32)> = [0u64, 31, total / 2 + 77, total - 1].iter().map(|i| {
                    let (row, j) = ((*i / d as u64) as u32, (*i % d as u64) as u32);
                    let rb = row_bags(row, rw4);
                    let bag = [rb[4 * (j / 32) as usize], rb[4 * (j / 32) as usize + 1], rb[4 * (j / 32) as usize + 2], rb[4 * (j / 32) as usize + 3]];
                    (*i, cb[bags::ticket(&four, &bag, j % 32).unwrap_or(0) as usize].to_bits())
                }).collect();
                let check: Check = Box::new(move |read| {
                    let bad: Vec<String> = probes.iter().filter_map(|(i, v)| match read(wp_at + 4 * i) { Ok(got) if got == *v => None, Ok(got) => Some(format!("weight {i} reads {got:#010x}, its ticket's value is {v:#010x}")), Err(e) => Some(e) }).collect();
                    Ok((bad.is_empty(), if bad.is_empty() { "4 weights read back are their tickets' codebook values".to_string() } else { bad.join("; ") }))
                });
                tries.push(plain_try(name(format!("decode: the {d} x {d} bags decoded to plain floats on the card")), (built.kernel.words, built.kernel.registers, built.shared_bytes), g, b, Vec::new(), check));
            }
            // The 64 rows checked, and what the processor gets for them with each kind of weight.
            let mut rows: Vec<u32> = vec![0, 1, d / 2, d - 1];
            let mut seed = 0x9E37_79B9u32 ^ d;
            while rows.len() < 64 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                rows.push((seed >> 8) % d);
            }
            let be = |e: bags::Error| format!("step {n}: the bags: {e}");
            let expect4: Vec<u32> = rows.iter().map(|r| bags::row_sum(&four, &row_bags(*r, rw4), d, &cb4, &x, ACC, &fma).map(f32::to_bits)).collect::<Result<_, _>>().map_err(be)?;
            let expect2: Vec<u32> = rows.iter().map(|r| bags::row_sum(&two, &row_bags(*r, rw2), d, &cb2, &x, ACC, &fma).map(f32::to_bits)).collect::<Result<_, _>>().map_err(be)?;
            let expect8: Vec<u32> = rows.iter().map(|r| ticketmv8::row_sum(&row_bags(*r, rw8), d, &cb8, &x, ACC, &fma).map(f32::to_bits)).collect::<Result<_, _>>().map_err(|e| te("the 8-bit rows", e.to_string()))?;
            let product = Product { w: bags_va, x: x_va, y: y_va, m: d, n: d };
            let (grid, block) = ticketbase::grid(d, BLOCK_X).map_err(|e| te("the grid", e.to_string()))?;
            let as_floats = 4 * d as u64 * d as u64;
            let b = |built: ticketbase::Built| (built.kernel.words, built.kernel.registers, built.shared_bytes);
            let kernels: Vec<(String, (Vec<u32>, u32, u32), Vec<u32>, u64)> = vec![
                (format!("PLAIN 32-bit floats, {d} x {d} times a vector"), b(ticketbase::plain(&Product { w: wp_va, ..product }, BLOCK_X, ACC).map_err(|e| te("the plain product", e.to_string()))?), expect4.clone(), as_floats),
                (format!("GLADIATOR 2-bit tickets, {d} x {d} times a vector"), b(ticketmv::build(&two, ticketmv::Way::Booth, &product, &cb2, BLOCK_X, ACC).map_err(|e| te("the 2-bit product", e.to_string()))?), expect2, 4 * d as u64 * rw2 as u64),
                (format!("GLADIATOR 4-bit tickets, {d} x {d} times a vector"), b(ticketmv::build(&four, ticketmv::Way::Booth, &product, &cb4, BLOCK_X, ACC).map_err(|e| te("the 4-bit product", e.to_string()))?), expect4, 4 * d as u64 * rw4 as u64),
                (format!("GLADIATOR 8-bit tickets, {d} x {d} times a vector"), b(ticketmv8::build(&product, &cb8, BLOCK_X, ACC).map_err(|e| te("the 8-bit product", e.to_string()))?), expect8, 4 * d as u64 * rw8 as u64),
            ];
            for (label, built, expected, moved) in kernels {
                let poison: Vec<u64> = rows.iter().map(|r| y_at + 4 * *r as u64).collect();
                let checker = |expected: Vec<u32>, rows: Vec<u32>| -> Check {
                    Box::new(move |read| {
                        let mut bad = Vec::new();
                        for (r, bits) in rows.iter().zip(&expected) {
                            let got = read(y_at + 4 * *r as u64)?;
                            if got != *bits {
                                bad.push(format!("y[{r}] reads {got:#010x}, the processor gets {bits:#010x}"));
                            }
                        }
                        Ok((bad.is_empty(), if bad.is_empty() { "64 of 64 rows checked are bit for bit the processor's".to_string() } else { format!("{} of 64 rows checked are wrong: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                    })
                };
                let verify = name(format!("verify: {label}"));
                tries.push(plain_try(verify, built.clone(), grid, block, poison.clone(), checker(expected.clone(), rows.clone())));
                tries.push(Try { what: name(label), program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(2 * d as u64 * d as u64), poison, check: Some(checker(expected, rows.clone())), shared: built.2, sustain: Some(SUSTAIN), barriers: 0, rezero: Vec::new(), ring: Some(64), decode: Some((moved, as_floats)), probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
            }
        }
    }

    // THE QUEUE'S PROBES (only with --queue-probe; scripts/queue_probe.ps1): what `queueprobe`
    // says. Each kernel runs as 16 blocks of 64 threads; before each the 1024 words of the out
    // page are set to 0xDEADBEEF; after it every word and the counter are read and counted.
    if queue_probe {
        use vi0_arch::queueprobe::{self, BLOCKS, THREADS};
        let total = (BLOCKS * THREADS) as u64;
        let poison: Vec<u64> = (0..1024u64).map(|i| array_out + 4 * i).collect();
        let grid = [BLOCKS, 1, 1];
        let block = [THREADS, 1, 1];
        let qe = |what: &str, e: String| format!("step {n}: {what}: {e}");
        // A check: the counter (if any) against what it must be, and every word of out against `want`.
        let check_of = |counter: Option<(u64, u32)>, want: Box<dyn Fn(u64) -> u32>| -> Check {
            Box::new(move |read| {
                let mut wrong: Vec<String> = Vec::new();
                let mut right = 0u64;
                let mut kinds: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
                for i in 0..1024u64 {
                    let got = read(array_out + 4 * i)?;
                    if got == want(i) {
                        right += 1;
                    } else {
                        if wrong.len() < 6 {
                            wrong.push(format!("out[{i}] reads {got:#010x}, right is {:#010x}", want(i)));
                        }
                        *kinds.entry(got).or_insert(0) += 1;
                    }
                }
                let mut text = format!("{right} of 1024 words of out are right");
                let mut ok = right == 1024;
                if let Some((at, must)) = counter {
                    let got = read(at)?;
                    ok = ok && got == must;
                    text += &format!("; the counter reads {got} (right is {must})");
                }
                if !wrong.is_empty() {
                    let mut most: Vec<(u32, u64)> = kinds.into_iter().collect();
                    most.sort_by(|a, b| b.1.cmp(&a.1));
                    text += &format!("; wrong: {}; the commonest wrong values: {}", wrong.join("; "), most.iter().take(4).map(|(v, c)| format!("{v:#010x} x {c}")).collect::<Vec<_>>().join(", "));
                }
                Ok((ok, text))
            })
        };
        let counter = |i: u64| (result + 0x300 + 4 * i, result_va + 0x300 + 4 * i);
        let items = 12u32;
        let probes: Vec<(&'static str, Vec<u32>, u32, u8, Check)> = vec![
            ("probe 1, the atomic add: every thread adds 1 and stores what it got at out[that]", queueprobe::atomic(counter(0).1, out_va).map_err(|e| qe("probe 1", e))?, 0, 0, check_of(Some((counter(0).0, total as u32)), Box::new(move |i| if i < total { i as u32 } else { 0xDEAD_BEEF }))),
            ("probe 2, a store with a predicate: 0x2222 only from thread 0 of each block over 0x1111 from all", queueprobe::predicated_store(out_va).map_err(|e| qe("probe 2", e))?, 0, 0, check_of(None, Box::new(|i| if i % THREADS as u64 == 0 { 0x2222 } else { 0x1111 }))),
            ("probe 3, a shared store with a predicate, a barrier, and all read it: 0x700 + the block", queueprobe::predicated_shared(out_va).map_err(|e| qe("probe 3", e))?, 16, 1, check_of(None, Box::new(|i| 0x700 + (i / THREADS as u64) as u32))),
            ("probe 4, EXIT with a predicate: the second half of every block exits, the first stores 0x3333", queueprobe::predicated_exit(out_va).map_err(|e| qe("probe 4", e))?, 0, 0, check_of(None, Box::new(|i| if i % (THREADS as u64) < THREADS as u64 / 2 { 0x3333 } else { 0xDEAD_BEEF }))),
            ("probe 5, the atomic add with a predicate: only thread 0 of each block adds, and stores 0x500 + what it got", queueprobe::predicated_atomic(counter(1).1, out_va).map_err(|e| qe("probe 5", e))?, 0, 0, check_of(Some((counter(1).0, BLOCKS)), Box::new(|i| if i < BLOCKS as u64 { 0x500 + i as u32 } else { 0xDEAD_BEEF }))),
            ("probe 6, the queue's loop in small: 12 numbers taken by 16 blocks, every thread stores 0x9000 + the number", queueprobe::queue_loop(counter(2).1, out_va, items).map_err(|e| qe("probe 6", e))?, 16, 1, check_of(Some((counter(2).0, items + BLOCKS)), Box::new(move |i| if i < (items * THREADS) as u64 { 0x9000 + (i / THREADS as u64) as u32 } else { 0xDEAD_BEEF }))),
        ];
        // Probe 6 varied (run 43: probes 1 to 5 were right; in probe 6 threads 32..63 of every block
        // stored nothing): the item's register set to 0 first or not; the taker's instructions and
        // the exit reached by branches or carrying predicates; one pass or the loop. Every thread
        // also stores what it read as the item on its first pass (the `seen` page).
        let mut probes = probes;
        // The barrier asked so that luck cannot answer: one warp stores a marker, counts to 20000 and
        // stores the good word; the other waits at the barrier; all read the word after it. Four ways
        // of writing the barrier, the slow warp the first or the second.
        for slow in [0u8, 1] {
            for bit_80 in [false, true] {
                for plain_sched in [false, true] {
                    let good = 0x600D_0000 + ((slow as u32) << 8) + ((bit_80 as u32) << 4) + plain_sched as u32;
                    let what: &'static str = Box::leak(format!("barrier test: the slow warp is threads {}, the barrier {} bit 80, {}", if slow == 0 { "0..31" } else { "32..63" }, if bit_80 { "WITH" } else { "without" }, if plain_sched { "scheduling word PLAIN (delay 6, yield, no wait)" } else { "scheduling word VO'S (yield, wait for every barrier)" }).into_boxed_str());
                    let program = queueprobe::barrier_test(out_va, slow, 20000, good, queueprobe::BarForm { bit_80, plain_sched }).map_err(|e| qe(what, e))?;
                    probes.push((what, program, 16, 1, check_of(None, Box::new(move |_| good))));
                }
            }
        }
        let seen_poison: Vec<u64> = (0..1024u64).map(|i| array_a + 4 * i).collect();
        let mut variant_names: Vec<&'static str> = Vec::new();
        let mut k = 3u64;
        for once in [true, false] {
            for by_branch in [false, true] {
                for init in [false, true] {
                    let v = queueprobe::Variant { init, by_branch, once };
                    let what: &'static str = Box::leak(format!("probe 6 varied: {}, {}, {}", if once { "ONE PASS" } else { "THE LOOP" }, if by_branch { "taker and exit BY BRANCHES" } else { "taker and exit BY PREDICATES" }, if init { "item register SET TO 0 first" } else { "item register not set" }).into_boxed_str());
                    let program = queueprobe::queue_loop_with(counter(k).1, out_va, a_va, items, v).map_err(|e| qe(what, e))?;
                    let (counter_at, must) = (counter(k).0, if once { BLOCKS } else { items + BLOCKS });
                    k += 1;
                    let check: Check = Box::new(move |read| {
                        let want = |i: u64| -> u32 { if once { 0x9000 + (i / THREADS as u64) as u32 } else if i < (items * THREADS) as u64 { 0x9000 + (i / THREADS as u64) as u32 } else { 0xDEAD_BEEF } };
                        let (mut right, mut low_wrong, mut high_wrong) = (0u64, 0u64, 0u64);
                        let mut first: Vec<String> = Vec::new();
                        for i in 0..1024u64 {
                            let got = read(array_out + 4 * i)?;
                            if got == want(i) {
                                right += 1;
                            } else {
                                if i % (THREADS as u64) < 32 { low_wrong += 1 } else { high_wrong += 1 }
                                if first.len() < 3 {
                                    first.push(format!("out[{i}] reads {got:#010x}, right is {:#010x}", want(i)));
                                }
                            }
                        }
                        // What each warp of each block read on its first pass: blocks whose two warps read different things, and the values of the first blocks.
                        let mut split = 0u32;
                        let mut shown: Vec<String> = Vec::new();
                        for b in 0..BLOCKS as u64 {
                            let mut low: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
                            let mut high: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
                            for t in 0..THREADS as u64 {
                                let v = read(array_a + 4 * (b * THREADS as u64 + t))?;
                                if t < 32 { low.insert(v); } else { high.insert(v); }
                            }
                            if low != high {
                                split += 1;
                            }
                            if b < 3 {
                                let f = |s: &std::collections::BTreeSet<u32>| s.iter().take(3).map(|v| format!("{v:#x}")).collect::<Vec<_>>().join(",");
                                shown.push(format!("block {b}: threads 0..31 read {{{}}}, threads 32..63 read {{{}}}", f(&low), f(&high)));
                            }
                        }
                        let got = read(counter_at)?;
                        let ok = right == 1024 && got == must;
                        Ok((ok, format!("{right} of 1024 words of out are right (wrong: {low_wrong} from threads 0..31, {high_wrong} from threads 32..63{}); the counter reads {got} (right is {must}); first-pass item: {split} of {BLOCKS} blocks whose two warps read different things; {}", if first.is_empty() { String::new() } else { format!("; {}", first.join("; ")) }, shown.join("; "))))
                    });
                    variant_names.push(what);
                    probes.push((what, program, 16, 1, check));
                }
            }
        }
        for (what, program, shared, barriers, check) in probes {
            let poison: Vec<u64> = if variant_names.contains(&what) { poison.iter().chain(&seen_poison).copied().collect() } else { poison.clone() };
            tries.push(Try { what, program, registers: 24 + sm70::RESERVED_GPRS, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison: poison.clone(), check: Some(check), shared, sustain: None, barriers, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() });
        }
    }

    // LOSSLESS-FIX (only with --lossless-fix; scripts/lossless_fix.ps1): the lossless gladiators
    // with the feeding fix. TEST WEIGHTS (random sign and mantissa from a rule, exponents of a bell
    // shape: not a model's). Every result is compared with the processor over the UNCOMPRESSED BF16
    // weights before timing; a result that differs in one bit stops the run.
    // 1. `lossloop`: segments of 64 weights decoded once a tile into registers, feeding the
    //    4-chain loop; 8192 x 8192 threads, 16384 multiply-adds a thread; each weight used once and
    //    64 times; with and without the stage timing.
    // 2. `gemvseg`: the decode GEMV 8192 x 8192 times a vector, 8 threads a row, as lossless
    //    gladiators (segments of 64, the table in shared memory) and as uncompressed BF16 through
    //    the very same kernel; all 8192 rows compared.
    if lossless_fix {
        use vi0_arch::gemvseg::{self, Weights};
        use vi0_arch::lossless;
        use vi0_arch::lossloop::{self, Coded};
        use vi0_arch::ticketbase::{self, WordRule};
        const D: u32 = 8192;
        const SEG: u32 = 64;
        const SUSTAIN: f64 = 70.0;
        const CHUNKS: u32 = 8;
        let (plane_at, plane_va) = f_placed[0];
        let (side_at, side_va) = f_placed[1];
        let (stream_at, stream_va) = f_placed[7];
        let (w_at, w_va) = f_placed[8];
        let (out_at, out_va) = f_placed[9];
        let words = WordRule { mul: 0x9E37_79B1, add: 0x7F4A_7C15 };
        let name = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let te = |what: &str, e: String| format!("step {n}: {what}: {e}");
        let fma = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let plain_try = |what: &'static str, built: (Vec<u32>, u32, u32), grid: [u32; 3], block: [u32; 3], poison: Vec<u64>, check: Check| Try { what, program: built.0, registers: built.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: None, poison, check: Some(check), shared: built.2, sustain: None, barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: None, requires: None, effective: None, seconds: None, choose: Vec::new(), stamps: false, more: Vec::new() };
        let mut probe_number = 0u64;
        let mut clock_probe = || -> R<(Vec<u32>, u64)> {
            let at = 0x200 + 8 * probe_number;
            probe_number += 1;
            let cs2r: sm70::Inst = [0x805 | 7 << 12 | 4 << 16, 0, 0x50 << 8 | 1 << 16, sm70::nop()[3]];
            let lines = vec![
                (sm70::mov_imm(0, result_va as u32).map_err(e)?, Kind::Fixed),
                (sm70::mov_imm(1, (result_va >> 32) as u32).map_err(e)?, Kind::Fixed),
                (cs2r, Kind::Fixed),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 4, at as i32).map_err(e)?, Kind::Store),
                (sm70::nop(), Kind::Nop),
                (sm70::store_global_32(0, 5, at as i32 + 4).map_err(e)?, Kind::Store),
                (sm70::exit(), Kind::Exit),
            ];
            Ok((scheduled(&lines)?, at))
        };
        // The places in the side region (4096 set's X, 64 MiB).
        let (g_offsets, l_offsets, g_table, l_table, l_stats, g_stats, x_off, y_off) = (0u64, 8u64 << 20, 16u64 << 20, 17u64 << 20, 32u64 << 20, 40u64 << 20, 48u64 << 20, 50u64 << 20);
        let (l_plane, l_stream) = (64u64 << 20, 128u64 << 20);
        let bytes_of = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut write_words = |what: &str, at: u64, data: &[u32]| -> R<()> {
            for (c, piece) in data.chunks(1 << 16).enumerate() {
                window.write(&mut io, at + 4 * ((c as u64) << 16), &bytes_of(piece)).map_err(|e| format!("step {n}: writing {what}: {e}"))?;
            }
            for i in [0usize, data.len() / 2, data.len() - 1] {
                let got = window.read32(&mut io, at + 4 * i as u64).map_err(|e| format!("step {n}: reading {what} back: {e}"))?;
                if got != data[i] {
                    return Err(format!("step {n}: {what}: word {i} reads back {got:#010x}, written {:#010x}", data[i]));
                }
            }
            Ok(())
        };
        // Test weights: byte i from the rule's word i / 4, the exponent from a bell shape.
        let make = |count: usize, first: u64, seed: u64| -> Vec<u16> {
            let mut state = seed;
            (0..count).map(|k| {
                let i = first + k as u64;
                let mut sum = 0f32;
                for _ in 0..12 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    sum += (state >> 40) as f32 / 16_777_216.0;
                }
                let exponent = ((((sum - 6.0) * 0.05).to_bits() >> 23) & 0xFF) as u8;
                let byte = (ticketbase::word(&words, i / 4) >> (8 * (i % 4))) as u8;
                lossless::join(byte, exponent)
            }).collect()
        };
        let started = Instant::now();
        // 1. THE LOOP: 2^18 segments of 64 weights (16 Mi weights), plane bytes at l_plane in the plane region (made on the card by the rule, from word l_plane / 4 on).
        let span = 1u32 << 18;
        let l_weights = make((span * SEG) as usize, l_plane, 0x5EED_0001);
        let l_packed = lossless::encode(&l_weights, span, SEG).map_err(|e| te("coding the loop's weights", e.to_string()))?;
        log.say(&format!("  lossless-fix, the loop: {} segments of {SEG} weights, {:.3} bits a weight + {:.3} for the offsets; the stream {} bytes", span, lossless::bits_per_weight(&l_packed), 32.0 / SEG as f64, 4 * l_packed.stream.len()));
        write_words("the loop's offsets", side_at + l_offsets, &l_packed.row_offsets)?;
        write_words("the loop's table", side_at + l_table, &l_packed.table)?;
        write_words("the loop's stream", stream_at + l_stream, &l_packed.stream)?;
        // 2. THE GEMV: 8192 x 8192 weights, segments of 64 (128 a row).
        let g_weights = make((D * D) as usize, 0, 0x5EED_0002);
        let g_packed = lossless::encode(&g_weights, D * D / SEG, SEG).map_err(|e| te("coding the GEMV's weights", e.to_string()))?;
        let g_bits = lossless::bits_per_weight(&g_packed);
        log.say(&format!("  lossless-fix, the GEMV: 8192 x 8192 weights in segments of {SEG}: {g_bits:.3} bits a weight + {:.3} for the offsets = {:.3}; the stream {} bytes, uncompressed BF16 {} bytes", 32.0 / SEG as f64, g_bits + 32.0 / SEG as f64, 4 * g_packed.stream.len(), 2 * D as u64 * D as u64));
        write_words("the GEMV's offsets", side_at + g_offsets, &g_packed.row_offsets)?;
        write_words("the GEMV's table", side_at + g_table, &g_packed.table)?;
        write_words("the GEMV's stream", stream_at, &g_packed.stream)?;
        write_words("the uncompressed BF16 weights", w_at, &vi0_arch::bf16mv::pack_bf16(&g_weights))?;
        let mut xr = 0x1357_9BDFu64;
        let x: Vec<f32> = (0..D).map(|_| { xr = xr.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (xr >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0 }).collect();
        write_words("x", side_at + x_off, &x.iter().map(|v| v.to_bits()).collect::<Vec<_>>())?;
        log.say(&format!("  lossless-fix: the weights made, coded and written into the card's memory in {:.1} s", started.elapsed().as_secs_f64()));
        // The plane, made on the card by the rule: 64 Mi bytes for the GEMV, then 16 Mi for the loop (its bytes are the rule's from word l_plane / 4 on).
        {
            let plane_words = ((l_plane + (span as u64 * SEG as u64)) / 4) as u32;
            let built = ticketbase::fill_words(plane_va, 0, plane_words, &words, 1024).map_err(|e| te("making the plane", e.to_string()))?;
            let (grid, block) = ticketbase::grid(plane_words, 1024).map_err(|e| te("making the plane", e.to_string()))?;
            let probes = [0u64, 1, plane_words as u64 / 2 + 7, plane_words as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(plane_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            let mut t = plain_try("lossless-fix: the sign-and-mantissa planes made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, Vec::new(), check);
            t.barriers = 0;
            tries.push(t);
        }
        for (k, (packed, plane)) in [(&g_packed, 0u64), (&l_packed, l_plane)].into_iter().enumerate() {
            for i in [0usize, 5, packed.plane.len() / 2, packed.plane.len() - 1] {
                if packed.plane[i] != ticketbase::word(&words, plane / 4 + i as u64) {
                    return Err(format!("step {n}: coded set {k}: plane word {i} is not the rule's"));
                }
            }
        }
        // 1. The loop's kernels.
        let l_coded = Coded { stream: stream_va + l_stream, stream_words: l_packed.stream.len() as u32 - 2, offsets: side_va + l_offsets, table: side_va + l_table, plane: plane_va + l_plane };
        let total_threads = D as u64 * D as u64;
        let mut checked: Vec<u64> = vec![0, 1, 255, 256, total_threads / 2, total_threads - 1];
        let mut seed = 0x9E37_79B9u32;
        while checked.len() < 64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            checked.push((seed as u64 * 0x1_0001) % total_threads);
        }
        let seg_weights = |s: u32| -> Vec<u16> { l_weights[(s * SEG) as usize..((s + 1) * SEG) as usize].to_vec() };
        let stage_text = |sums: [u64; 4], names: [&str; 4]| -> String {
            let all: u64 = sums.iter().sum::<u64>().max(1);
            format!("; STAGES (cycles of thread 0 of the blocks read, mean a thread): {}", (0..4).map(|k| format!("{} {:.0} ({:.2} %)", names[k], sums[k] as f64 / 256.0, 100.0 * sums[k] as f64 / all as f64)).collect::<Vec<_>>().join(", "))
        };
        for (uses, timed) in [(1u32, false), (1, true)] {
            let shape = lossloop::Shape { out: out_va, coded: l_coded, span, seg: SEG, grid: [D / 16, D / 16], block: [16, 16], tiles: 16384 / SEG / uses, rounds: uses, add: 1.0, timed: if timed { Some(side_va + l_stats) } else { None } };
            let built = lossloop::build(&shape).map_err(|e| te("the lossless loop", e.to_string()))?;
            let expected: Vec<u32> = checked.iter().map(|t| lossloop::expected(&shape, *t, &seg_weights, &fma)).collect();
            let label = name(format!("LOSSLESS gladiators feeding the 4-chain FMA loop (lossloop: segments of {SEG} decoded once a tile, the table in shared memory): each weight used {uses} times{}", if timed { ", WITH STAGE TIMING" } else { "" }));
            let poison: Vec<u64> = checked.iter().map(|t| out_at + 4 * t).collect();
            let (stats_at, checked2) = (side_at + l_stats, checked.clone());
            let checker = move |expected: Vec<u32>| -> Check {
                let checked = checked2.clone();
                Box::new(move |read| {
                    let mut bad = Vec::new();
                    for (t, bits) in checked.iter().zip(&expected) {
                        let got = read(out_at + 4 * t)?;
                        if got != *bits {
                            bad.push(format!("thread {t} stored {got:#010x}, the uncompressed BF16 weights give {bits:#010x}"));
                        }
                    }
                    let mut stages = String::new();
                    if timed {
                        let mut sums = [0u64; 4];
                        for q in 0..256u64 {
                            let block = q * 1024 + 7;
                            for k in 0..4u64 {
                                sums[k as usize] += read(stats_at + 16 * block + 4 * k)? as u64;
                            }
                        }
                        stages = stage_text(sums, ["setup", "FEEDING", "MULTIPLY-ADDS", "store"]);
                    }
                    Ok((bad.is_empty(), if bad.is_empty() { format!("BIT-EXACT: 64 of 64 threads checked stored bit for bit the word of the uncompressed BF16 weights{stages}") } else { format!("NOT BIT-EXACT: {} of 64 threads differ: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                })
            };
            let verify = name(format!("verify: {label}"));
            let b3 = (built.words, built.registers, built.shared_bytes);
            tries.push(plain_try(verify, b3.clone(), [D / 16, D / 16, 1], [16, 16, 1], poison.clone(), checker(expected.clone())));
            tries.push(Try { what: label, program: b3.0, registers: b3.1, grid: [D / 16, D / 16, 1], block: [16, 16, 1], expects: Vec::new(), arrays: false, floats: None, timed: Some(lossloop::operations(&shape)), poison, check: Some(checker(expected)), shared: b3.2, sustain: Some(SUSTAIN), barriers: 1, rezero: Vec::new(), ring: None, decode: None, probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: Some(1.0), seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
        }
        // 2. THE DECODE GEMV, every kind of weights through the one kernel (`gemvseg`), every row
        // compared with the processor. First as before (one thread a row, blocks of 256 threads):
        // 32-bit floats and 2-bit tickets; then with the fixes (8 threads a row, blocks of 1024
        // threads = 128 rows, x copied once a block into shared memory where it fits): floats,
        // BF16, 2-bit tickets, lossless; then three of them again with the stage timing.
        let (tw_at, tw_va) = f_placed[2];
        let (fw_at, fw_va) = f_placed[10];
        let fw_rule = fpfill::Rule { first: 0x3E80_0000, step: 4, wrap: 1 << 20 };
        let codebook = { let cb = vi0_arch::bags::codebook_uniform(-1.0, 1.0, 4); [cb[0], cb[1], cb[2], cb[3]] };
        // The 2-bit tickets and the floats, made on the card by rules.
        {
            let tw_words = D * D / 16;
            let built = ticketbase::fill_words(tw_va, 0, tw_words, &words, 1024).map_err(|e| te("making the tickets", e.to_string()))?;
            let (grid, block) = ticketbase::grid(tw_words, 1024).map_err(|e| te("making the tickets", e.to_string()))?;
            let probes = [0u64, 1, tw_words as u64 / 2 + 7, tw_words as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(tw_at + 4 * e) { Ok(got) if got == ticketbase::word(&words, *e) => None, Ok(got) => Some(format!("word {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 words read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            let mut t = plain_try("lossless-fix: the 2-bit tickets made on the card", (built.kernel.words, built.kernel.registers, built.shared_bytes), grid, block, Vec::new(), check);
            t.barriers = 0;
            tries.push(t);
        }
        for (first, count) in fpfill::runs(D as u64 * D as u64, &fw_rule) {
            let kernel = fpfill::fill(fw_va + 4 * first, count, &fw_rule, 1024, Sched::Serial { delay: 15 }).map_err(|e| te("filling the floats", e.to_string()))?;
            let (grid, block) = fpfill::grid_for_fill(count, 1024).map_err(|e| te("filling the floats", e.to_string()))?;
            let probes = [first, first + 1, first + count as u64 / 2, first + count as u64 - 1];
            let check: Check = Box::new(move |read| {
                let bad: Vec<String> = probes.iter().filter_map(|e| match read(fw_at + 4 * e) { Ok(got) if got == fpfill::value(&fw_rule, *e) => None, Ok(got) => Some(format!("element {e} reads {got:#010x}")), Err(e) => Some(e) }).collect();
                Ok((bad.is_empty(), if bad.is_empty() { "4 elements read back follow the rule".to_string() } else { bad.join("; ") }))
            });
            let mut t = plain_try(name(format!("lossless-fix: the floats made on the card, elements {first}..{}", first + count as u64)), (kernel.words, kernel.registers, 0), grid, block, Vec::new(), check);
            t.barriers = 0;
            tries.push(t);
        }
        let g_coded = Coded { stream: stream_va, stream_words: g_packed.stream.len() as u32 - 2, offsets: side_va + g_offsets, table: side_va + g_table, plane: plane_va };
        let lossless_bytes = 4 * g_packed.stream.len() as u64 + 4 * (D as u64 * D as u64 / SEG as u64) + D as u64 * D as u64;
        // What the processor gets for every row, for each kind of values, for 1 and 8 threads a row.
        let rows_of = |values: &dyn Fn(usize) -> Vec<f32>, chunks: u32| -> Vec<u32> { (0..D as usize).map(|row| gemvseg::expected_row_values(&values(row), &x, chunks, &fma)).collect() };
        let bf16_values = |row: usize| -> Vec<f32> { g_weights[row * D as usize..(row + 1) * D as usize].iter().map(|w| f32::from_bits((*w as u32) << 16)).collect() };
        let float_values = |row: usize| -> Vec<f32> { (0..D as u64).map(|j| f32::from_bits(fpfill::value(&fw_rule, row as u64 * D as u64 + j))).collect() };
        let ticket_values = |row: usize| -> Vec<f32> { (0..D as u64).map(|j| { let i = row as u64 * D as u64 + j; codebook[(ticketbase::word(&words, i / 16) >> (2 * (i % 16)) & 3) as usize] }).collect() };
        log.say("  lossless-fix: computing every row of every GEMV on the processor");
        let expect_float_1 = rows_of(&float_values, 1);
        let expect_ticket_1 = rows_of(&ticket_values, 1);
        let expect_float_8 = rows_of(&float_values, CHUNKS);
        let expect_bf16_8 = rows_of(&bf16_values, CHUNKS);
        let expect_ticket_8 = rows_of(&ticket_values, CHUNKS);
        // (label, weights, chunks, threads, x in shared memory, timed, the expected rows, bytes of weights loaded)
        let float_w = Weights::Float { w: fw_va };
        let ticket_w = Weights::Tickets2 { w: tw_va, codebook };
        let lossless_w = Weights::Lossless { coded: g_coded, seg: SEG };
        let bf16_w = Weights::Plain { w: w_va };
        let gemvs: Vec<(&str, Weights, u32, u32, bool, bool, &Vec<u32>, u64)> = vec![
            ("FP32, as before (1 thread a row, blocks of 256)", float_w, 1, 256, false, false, &expect_float_1, 4 * D as u64 * D as u64),
            ("2-BIT GLADIATORS, as before (1 thread a row, blocks of 256)", ticket_w, 1, 256, false, false, &expect_ticket_1, D as u64 * D as u64 / 4),
            ("FP32, FIXED (8 threads a row, 64 rows a block, x in shared memory)", float_w, CHUNKS, 512, true, false, &expect_float_8, 4 * D as u64 * D as u64),
            ("BF16, FIXED (8 threads a row, 64 rows a block, x in shared memory)", bf16_w, CHUNKS, 512, true, false, &expect_bf16_8, 2 * D as u64 * D as u64),
            ("2-BIT GLADIATORS, FIXED (8 threads a row, 64 rows a block, x in shared memory, nibble table)", ticket_w, CHUNKS, 512, true, false, &expect_ticket_8, D as u64 * D as u64 / 4),
            ("LOSSLESS GLADIATORS, FIXED (8 threads a row, 64 rows a block, segments of 64, the table in shared memory)", lossless_w, CHUNKS, 512, false, false, &expect_bf16_8, lossless_bytes),
            ("FP32, FIXED, WITH STAGE TIMING", float_w, CHUNKS, 512, true, true, &expect_float_8, 4 * D as u64 * D as u64),
            ("2-BIT GLADIATORS, FIXED, WITH STAGE TIMING", ticket_w, CHUNKS, 512, true, true, &expect_ticket_8, D as u64 * D as u64 / 4),
            ("LOSSLESS GLADIATORS, FIXED, WITH STAGE TIMING", lossless_w, CHUNKS, 512, false, true, &expect_bf16_8, lossless_bytes),
        ];
        for (what, weights, chunks, threads, x_shared, timed, expected, moved) in gemvs {
            let s = gemvseg::Shape { weights, x: side_va + x_off, y: side_va + y_off, m: D, n: D, chunks, threads, x_shared, timed: if timed { Some(side_va + g_stats) } else { None } };
            let built = gemvseg::build(&s).map_err(|e| te("the GEMV", e.to_string()))?;
            let (grid, block) = gemvseg::grid(&s);
            let (blocks_an_sm, warps_an_sm) = gemvseg::occupancy(built.registers, built.shared_bytes, threads);
            let label = name(format!("GEMV 8192 x 8192 times a vector (gemvseg), {what}: {} registers, {} bytes of shared memory, {} blocks; computed occupancy {blocks_an_sm} blocks = {warps_an_sm} of 48 warps an SM", built.registers, built.shared_bytes, grid[0]));
            let (y_at, stats_at, rows, blocks) = (side_at + y_off, side_at + g_stats, expected.clone(), grid[0] as u64);
            let is_lossless = matches!(weights, Weights::Lossless { .. });
            let checker = move || -> Check {
                let rows = rows.clone();
                Box::new(move |read| {
                    let mut bad = Vec::new();
                    for (r, bits) in rows.iter().enumerate() {
                        let got = read(y_at + 4 * r as u64)?;
                        if got != *bits {
                            bad.push(format!("y[{r}] reads {got:#010x}, the processor gets {bits:#010x}"));
                        }
                    }
                    let mut stages = String::new();
                    if timed {
                        let mut sums = [0u64; 4];
                        let step = (blocks / 64).max(1);
                        let read_blocks = blocks.min(64);
                        for q in 0..read_blocks {
                            for k in 0..4u64 {
                                sums[k as usize] += read(stats_at + 16 * (q * step) + 4 * k)? as u64;
                            }
                        }
                        let all: u64 = sums.iter().sum::<u64>().max(1);
                        let names = ["setup", "FEEDING (weights loaded and opened)", "X AND MULTIPLY-ADDS", "sums added and stored"];
                        stages = format!("; STAGES (cycles of thread 0 of {read_blocks} blocks, mean a thread): {}", (0..4).map(|k| format!("{} {:.0} ({:.2} %)", names[k], sums[k] as f64 / read_blocks as f64, 100.0 * sums[k] as f64 / all as f64)).collect::<Vec<_>>().join(", "));
                    }
                    let exact = if is_lossless { "BIT-EXACT: all 8192 rows are bit for bit the processor's over the uncompressed BF16 weights" } else { "all 8192 rows are bit for bit the processor's" };
                    Ok((bad.is_empty(), if bad.is_empty() { format!("{exact}{stages}") } else { format!("WRONG: {} of 8192 rows differ: {}", bad.len(), bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")) }))
                })
            };
            let poison: Vec<u64> = (0..64u64).map(|r| side_at + y_off + 4 * (r * 128)).collect();
            let verify = name(format!("verify: {label}"));
            let b3 = (built.words, built.registers, built.shared_bytes);
            tries.push(plain_try(verify, b3.clone(), grid, block, poison.clone(), checker()));
            tries.push(Try { what: label, program: b3.0, registers: b3.1, grid, block, expects: Vec::new(), arrays: false, floats: None, timed: Some(gemvseg::operations(&s)), poison, check: Some(checker()), shared: b3.2, sustain: Some(SUSTAIN), barriers: 1, rezero: Vec::new(), ring: Some(16), decode: Some((moved, 2 * D as u64 * D as u64)), probes: Some([clock_probe()?, clock_probe()?]), requires: Some(verify), effective: None, seconds: None, choose: Vec::new(), stamps: true, more: Vec::new() });
        }
    }

    // All code is written before the first launch; launch.rs sends the invalidation only
    // for code written later, and none is. Kernels with the same words share one code slot.
    let mut slot_of: std::collections::HashMap<Vec<u32>, u64> = std::collections::HashMap::new();
    for t in &tries {
        for program in std::iter::once(&t.program).chain(&t.more).chain(t.choose.iter().flat_map(|c| c.programs.iter())).chain(t.probes.iter().flat_map(|p| p.iter().map(|q| &q.0))) {
            if program.is_empty() || slot_of.contains_key(program) {
                continue;
            }
            let k = slot_of.len() as u64;
            if program.len() as u64 * 4 > slot || (k + 1) * slot > code_pages * 4096 {
                return Err(format!("step {n}: {}: the kernel is {} bytes (its slot holds {slot}), or the code region is full ({k} kernels)", t.what, program.len() * 4));
            }
            window.write(&mut io, code + slot * k, &sm70::code_bytes(program)).map_err(|e| format!("step {n}, {}: {e}", t.what))?;
            slot_of.insert(program.clone(), k);
        }
    }
    let mut outcomes: Vec<(String, bool)> = Vec::new();
    let mut speeds: Vec<String> = Vec::new();
    let left_out = 0usize;
    let mut launched = 0u64; // launches so far: the index of the next GPFIFO entry and command slot
    let mut ringed = 0u64; // of them, the launches whose descriptor and mark lived in the ring: `launched - ringed` is the next descriptor and mark of the others
    // The ring: the last RING descriptor slots and mark slots of their regions.
    const RING: u64 = 512;
    let ring_descriptor = descriptor_pages * 4096 / 0x100 - RING;
    let ring_mark = MARK_PAGES * 4096 / 16 - RING;
    let mut decode_table: Vec<String> = Vec::new();
    // The median time in milliseconds of every launch timed by the card's clock, and whether it was right.
    let mut medians: std::collections::HashMap<&'static str, (f64, bool)> = std::collections::HashMap::new();
    // The launches that were right, by name.
    let mut passed: std::collections::HashSet<&'static str> = std::collections::HashSet::new();
    // The rows of bench_stable's table.
    let mut table: Vec<String> = Vec::new();
    for t in tries.iter() {
        let what = t.what;
        // What is launched: the Try's own kernels, or the best of its candidates.
        let chosen: Option<&Candidate> = if t.choose.is_empty() {
            None
        } else {
            let best = t.choose.iter().filter_map(|c| medians.get(c.measured_by).filter(|m| m.1).map(|m| (m.0, c))).min_by(|x, y| x.0.total_cmp(&y.0));
            match best {
                Some((ms, c)) => {
                    log.say(&format!("  -- {what} --"));
                    log.say(&format!("  chosen: the setting of `{}` (median {ms:.3} ms there)", c.measured_by));
                    for other in &t.choose {
                        log.say(&format!("    {}: {}", other.measured_by, medians.get(other.measured_by).map_or("not measured".to_string(), |m| format!("{:.3} ms, {}", m.0, if m.1 { "right" } else { "WRONG" }))));
                    }
                    Some(c)
                }
                None => {
                    log.say(&format!("  -- {what} --"));
                    log.say("  NOT LAUNCHED: none of its candidate settings was measured and right");
                    outcomes.push((format!("{what}: NOT LAUNCHED: none of its candidate settings was measured and right"), false));
                    continue;
                }
            }
        };
        let (e_program, e_more): (&Vec<u32>, Vec<&Vec<u32>>) = match chosen {
            Some(c) => (&c.programs[0], c.programs[1..].iter().collect()),
            None => (&t.program, t.more.iter().collect()),
        };
        let (e_registers, e_grid, e_block, e_shared) = chosen.map_or((t.registers, t.grid, t.block, t.shared), |c| (c.registers, c.grid, c.block, c.shared));
        let e_check: Option<&Check> = chosen.map(|c| &c.check).or(t.check.as_ref());
        let e_barriers: u8 = chosen.map_or(t.barriers, |c| c.barriers);
        let e_rezero: &Vec<u64> = chosen.map_or(&t.rezero, |c| &c.rezero);
        if let Some(needed) = t.requires {
            if !passed.contains(needed) {
                log.say(&format!("  -- {what} --"));
                log.say(&format!("  NOT RUN: `{needed}` was not right"));
                outcomes.push((format!("{what}: NOT RUN: `{needed}` was not right"), false));
                continue;
            }
        }
        if let Some(total) = t.sustain {
            // A sustained run: the card always has launches waiting, the kernels taken in turn, until
            // `total` seconds of the card's own clock have passed since the first launch ended.
            const WARM_UP: f64 = 10.0;
            log.say(&format!("  -- {what} --"));
            let kernels: Vec<&Vec<u32>> = std::iter::once(e_program).chain(e_more.iter().copied()).collect();
            let operations_each = t.timed.unwrap_or(0) as f64;
            for at in &t.poison {
                window.write32(&mut io, *at, 0xDEAD_BEEF).map_err(|e| format!("step {n}, {what}: {e}"))?;
            }
            let mut sent: Vec<(u64, u32)> = Vec::new(); // the mark's place and word of every launch sent
            let mut sent_kernel: Vec<Option<usize>> = Vec::new(); // which of the Try's kernels each launch was (None: a probe)
            let mut stamps: Vec<u64> = Vec::new();      // the card's time in the mark of every launch done
            let mut stop = false;
            let mut closed = t.probes.is_none(); // the last probe has been sent (or there is none)
            let mut trouble: Option<String> = None;
            let began = Instant::now();
            loop {
                let mut submitted = false;
                while (!stop || !closed) && sent.len() - stamps.len() < t.ring.unwrap_or(4) {
                    let li = launched;
                    // The descriptor's and the mark's slot: the next free one, or one of the ring.
                    let (di, mi) = match t.ring {
                        Some(_) => (ring_descriptor + sent.len() as u64 % RING, ring_mark + sent.len() as u64 % RING),
                        None => (li - ringed, li - ringed),
                    };
                    if t.ring.is_none() && (di + 1 > ring_descriptor || mi + 1 > ring_mark) {
                        trouble = Some(format!("the regions hold no more launches ({li} so far)"));
                        stop = true;
                        closed = true;
                        break;
                    }
                    // With probes, the first launch and the last are the clock probes.
                    let probe: Option<&Vec<u32>> = match &t.probes {
                        Some(p) if sent.is_empty() => Some(&p[0].0),
                        Some(p) if stop => {
                            closed = true;
                            Some(&p[1].0)
                        }
                        _ => None,
                    };
                    let program = probe.unwrap_or(kernels[sent.len() % kernels.len()]);
                    sent_kernel.push(if probe.is_some() { None } else { Some(sent.len() % kernels.len()) });
                    let mark = (16 * mi, 0xD0E0_0001u32.wrapping_add(li as u32));
                    if t.ring.is_some() {
                        // The slot has held another launch's mark: its word and its time are cleared before it is used again.
                        window.write(&mut io, marks_at + mark.0, &[0u8; 16]).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    }
                    let job = match probe {
                        Some(_) => launch::Job { program, registers: 6 + sm70::RESERVED_GPRS, grid: one.0, block: one.1, mark: Some((marks_va + mark.0, mark.1)), shared_bytes: 0, barriers: 0, four_word_mark: true },
                        None => launch::Job { program, registers: e_registers, grid: e_grid, block: e_block, mark: Some((marks_va + mark.0, mark.1)), shared_bytes: e_shared, barriers: e_barriers, four_word_mark: true },
                    };
                    let place = launch::Place { code_address: code_va + slot * slot_of[program], descriptor_address: descriptor_va + 0x100 * di, compute_class: generation.classes.compute, first_on_channel: li == 0, code_is_new: false };
                    let prepared = launch::prepare(&job, &place).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    window.write(&mut io, descriptor + 0x100 * di, &prepared.descriptor).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    let bytes: Vec<u8> = prepared.commands.iter().flat_map(|w| w.to_le_bytes()).collect();
                    window.write(&mut io, commands_at + 0x80 * (li % 512), &bytes).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    let entry = chanmem::gpfifo_entry(commands_va + 0x80 * (li % 512), prepared.commands.len() as u32).ok_or(format!("step {n}, {what}: the commands do not fit a GPFIFO entry"))?;
                    window.write(&mut io, gr_gpfifo + 8 * (li % 512), &entry).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    launched += 1;
                    sent.push(mark);
                    if t.ring.is_some() {
                        ringed += 1;
                        submitted = true;
                    } else {
                        window.write32(&mut io, gr_userd + chanmem::USERD_GP_PUT, (launched % 512) as u32).map_err(|e| format!("step {n}, {what}: {e}"))?;
                        chansubmit::ring_on(&mut io, gr.runlist, gr_chid);
                    }
                }
                if submitted {
                    // With a ring, one doorbell for all the launches just written.
                    window.write32(&mut io, gr_userd + chanmem::USERD_GP_PUT, (launched % 512) as u32).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    chansubmit::ring_on(&mut io, gr.runlist, gr_chid);
                }
                if stamps.len() == sent.len() {
                    break;
                }
                let (at, mark) = sent[stamps.len()];
                if window.read32(&mut io, marks_at + at).map_err(|e| format!("step {n}, {what}: {e}"))? == mark {
                    let lo = window.read32(&mut io, marks_at + at + 8).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    let hi = window.read32(&mut io, marks_at + at + 12).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    // In a ring slot the time was cleared: a zero means the card has written the word but not yet the time.
                    if t.ring.is_none() || lo != 0 || hi != 0 {
                        // A work queue's counter is set back to 0 for the kernel's next launch.
                        if let (Some(kernel), false) = (sent_kernel[stamps.len()], e_rezero.is_empty()) {
                            window.write32(&mut io, e_rezero[kernel % e_rezero.len()], 0).map_err(|e| format!("step {n}, {what}: {e}"))?;
                        }
                        stamps.push(lo as u64 | (hi as u64) << 32);
                        if stamps[stamps.len() - 1].saturating_sub(stamps[0]) as f64 >= total * 1e9 {
                            stop = true;
                        }
                    }
                }
                if began.elapsed().as_secs() >= 900 {
                    trouble = Some(format!("after 900 s on the host's clock {} of {} launches were done", stamps.len(), sent.len()));
                    break;
                }
            }
            card.check().map_err(|e| format!("step {n}, {what}: {e}"))?;
            // The marks' times must rise from launch to launch. The last probe is left out of this
            // check: run 37 showed with values that it is the one mark out of order (the one-thread
            // probe ended 5.7 ms BEFORE the kernel launch sent before it, so the card runs a launch
            // while the one before it is still ending); the samples never use its time.
            let ordered = if t.probes.is_some() { stamps.len().saturating_sub(1) } else { stamps.len() };
            let mut right = trouble.is_none() && stamps.len() == sent.len() && stamps[..ordered].windows(2).all(|p| p[1] > p[0]);
            let mut detail: Vec<String> = Vec::new();
            // The check of the marks' order, with its values: every launch whose mark's time is not above the one before.
            let out_of_order: Vec<usize> = (1..stamps.len()).filter(|k| stamps[*k] <= stamps[*k - 1]).collect();
            log.say(&format!("  check, all launches done: {} of {} marks read; check, the marks' times rise: {} of {} do not", stamps.len(), sent.len(), out_of_order.len(), stamps.len().saturating_sub(1)));
            for k in out_of_order.iter().take(8) {
                let around: Vec<String> = (k.saturating_sub(2)..(*k + 2).min(stamps.len())).map(|j| format!("launch {j}: {} ns", stamps[j])).collect();
                log.say(&format!("    launch {k} of {} (the last is {}; with probes the first and the last are the probes): {}", stamps.len(), stamps.len() - 1, around.join(", ")));
            }
            if out_of_order.iter().any(|k| *k < ordered) {
                detail.push(format!("{} marks' times do not rise (the first at launch {} of {})", out_of_order.len(), out_of_order[0], stamps.len()));
            }
            if let Some(why) = &trouble {
                detail.push(why.clone());
            }
            if let (Some(check), true) = (e_check, stamps.len() == sent.len()) {
                let mut reader = |at: u64| -> R<u32> { window.read32(&mut io, at).map_err(|e| format!("step {n}, {what}: {e}")) };
                let (ok, text) = check(&mut reader)?;
                right = right && ok;
                detail.push(text);
            }
            // The samples: every launch that ended after the warm-up and within the time, its own
            // operations over the time from the mark before it to its own.
            let mut samples: Vec<f64> = Vec::new();
            if stamps.len() > 1 && stamps.len() == sent.len() {
                let (from, until) = (stamps[0] as f64 + WARM_UP * 1e9, stamps[0] as f64 + total * 1e9);
                // With probes the first mark and the last are theirs, not the kernel's.
                let last_kernel = stamps.len() - if t.probes.is_some() { 2 } else { 1 };
                for k in 1..=last_kernel {
                    let (a, b) = (stamps[k - 1], stamps[k]);
                    if (b as f64) > from && (b as f64) <= until && b > a {
                        samples.push(operations_each / ((b - a) as f64 / 1e9) / 1e12);
                    }
                }
            }
            // The clock: the cycle counter's advance between the two probes over the card's own time between their marks.
            let mut clock: Option<f64> = None;
            if let (Some(p), true) = (&t.probes, stamps.len() == sent.len() && stamps.len() > 1) {
                let mut counter = |at: u64| -> R<u64> {
                    let lo = window.read32(&mut io, result + at).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    let hi = window.read32(&mut io, result + at + 4).map_err(|e| format!("step {n}, {what}: {e}"))?;
                    Ok(lo as u64 | (hi as u64) << 32)
                };
                let (c0, c1) = (counter(p[0].1)?, counter(p[1].1)?);
                let span = (stamps[stamps.len() - 1] - stamps[0]) as f64 / 1e9;
                log.say(&format!("  the cycle counter: {c0} at the first probe, {c1} at the last, {span:.3} s of the card's time between their marks"));
                if c1 > c0 && span > 0.0 {
                    clock = Some((c1 - c0) as f64 / span / 1e6);
                    log.say(&format!("  the cycle counter's rate: {:.1} MHz", (c1 - c0) as f64 / span / 1e6));
                } else {
                    right = false;
                    detail.push("the cycle counter did not advance between the probes".to_string());
                }
            }
            let mut row: Option<String> = None;
            // A second figure, by counting: the kernel's launches whose marks fall in the 60 s after the warm-up, over those 60 s.
            let mut counted: Option<f64> = None;
            if stamps.len() > 2 && stamps.len() == sent.len() {
                let (from, until) = (stamps[0] as f64 + WARM_UP * 1e9, stamps[0] as f64 + total * 1e9);
                let last_kernel = stamps.len() - if t.probes.is_some() { 2 } else { 1 };
                let inside = (1..=last_kernel).filter(|k| (stamps[*k] as f64) > from && (stamps[*k] as f64) <= until).count();
                let per_second = inside as f64 / (total - WARM_UP);
                counted = Some(per_second);
                log.say(&format!("  by counting: {inside} launches ended in the {} s after the warm-up: {per_second:.1} launches a second, {:.4} teraflops", total - WARM_UP, per_second * operations_each / 1e12));
            }
            if samples.is_empty() {
                let line = format!("{what}: SUSTAINED: no launch ended between {WARM_UP} s and {total} s after the first ({} launches done)", stamps.len());
                log.say(&format!("  {line}"));
                speeds.push(line);
                right = false;
            } else {
                let mut sorted = samples.clone();
                sorted.sort_by(|x, y| x.total_cmp(y));
                let median = sorted[(sorted.len() - 1) / 2];
                let whole = (stamps[stamps.len() - 1] - stamps[0]) as f64 / 1e9;
                let effective = t.effective.map_or(String::new(), |r| format!("; REAL floating-point operations executed: median {median:.4} teraflops; EFFECTIVE (the float product's operations this result stands for, {r} for each real one): median {:.4} teraflops", median * r));
                let line = format!("{what}: SUSTAINED by the card's own clock: {} launches after {WARM_UP} s of warm-up, within {total} s (the run lasted {whole:.1} s, {} launches in all): median {median:.4} teraflops, lowest {:.4}, highest {:.4}{effective}; card time from {} ns to {} ns{}", samples.len(), stamps.len(), sorted[0], sorted[sorted.len() - 1], stamps[0], stamps[stamps.len() - 1], if right { "" } else { " (BUT A RESULT IS WRONG OR THE RUN DID NOT END RIGHTLY: not a measurement)" });
                log.say(&format!("  {line}"));
                log.say(&format!("  the samples, teraflops: {}", samples.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" ")));
                speeds.push(line);
                // The table's row. 29.15 teraflops is 5888 cores x 2 x 2475.4 MHz.
                const PEAK: f64 = 29.15;
                const PEAK_MHZ: f64 = 2475.4;
                let (clock_text, at_clock) = match clock {
                    Some(mhz) => (format!("{mhz:.1} MHz"), format!("{:.2} % of {:.2}", 100.0 * median / (PEAK * mhz / PEAK_MHZ), PEAK * mhz / PEAK_MHZ)),
                    None => ("not measured".to_string(), "-".to_string()),
                };
                let flops = t.effective.map_or("-".to_string(), |r| format!("REAL {median:.4} / EFFECTIVE {:.4}", median * r));
                if let (Some((moved, as_floats)), Some(per_second)) = (t.decode, counted) {
                    // 504 GB/s: the RTX 4070's memory bandwidth as the owner gives it.
                    const BANDWIDTH: f64 = 504.0;
                    let seconds_each = operations_each / (median * 1e12);
                    let (real, effective) = (moved as f64 / seconds_each / 1e9, as_floats as f64 / seconds_each / 1e9);
                    decode_table.push(format!("| {what} | {:.1} us | {real:.1} GB/s ({:.1} %) | {effective:.1} GB/s ({:.1} %) | {median:.4} | {:.1} us by counting ({per_second:.0} a second) | {} |{}", seconds_each * 1e6, 100.0 * real / BANDWIDTH, 100.0 * effective / BANDWIDTH, 1e6 / per_second, samples.len(), if right { "" } else { " NOT A MEASUREMENT |" }));
                }
                row = Some(format!("| {what} | {median:.4} | {:.4} | {:.4} | {} | {clock_text} | {:.2} % | {at_clock} | {flops} |", sorted[0], sorted[sorted.len() - 1], samples.len(), 100.0 * median / PEAK));
            }
            let heard = listen(&mut line, log, if right { 300 } else { 1500 });
            let stopped = heard.iter().any(|e| matches!(e, bootloop::Event::OsErrorLog(_)) || matches!(e, bootloop::Event::Other { function, .. } if *function == rpc::RC_TRIGGERED || *function == rpc::MMU_FAULT_QUEUED));
            let outcome = format!("{what}: {}{}{}", if right && !stopped { "RIGHT" } else { "WRONG" }, if detail.is_empty() { String::new() } else { format!("; {}", detail.join("; ")) }, if stopped { "; the card stopped the channel" } else { "" });
            log.say(&format!("  after {} ms: {outcome}", began.elapsed().as_millis()));
            if right && !stopped {
                passed.insert(what);
            }
            if let Some(r) = row {
                table.push(if right && !stopped { r } else { format!("{r} NOT A MEASUREMENT: a result was wrong or the run did not end rightly |") });
            }
            outcomes.push((outcome, right && !stopped));
            if stopped {
                break;
            }
            continue;
        }
        let group = 1 + e_more.len() as u64;
        if group > 500 || launched - ringed + group > ring_descriptor || launched - ringed + group > ring_mark {
            return Err(format!("step {n}, {what}: too many launches for the regions ({} so far, {group} more)", launched));
        }
        if chosen.is_none() {
            log.say(&format!("  -- {what} --"));
        }
        if group > 1 {
            log.say(&format!("  {group} kernels with one doorbell; the first one's code:"));
        }
        for (j, inst) in e_program.chunks(4).enumerate() {
            let inst: [u32; 4] = inst.try_into().map_err(|_| format!("step {n}, {what}: the kernel is not whole instructions"))?;
            log.say(&format!("  {:04x}: {}   {}", j * 16, sm70fp::describe(&inst), sm70sched::describe(inst[3])));
        }
        let marks: Vec<(u64, u32)> = (0..group).map(|q| (16 * (launched - ringed + q), 0xD0E0_0001u32.wrapping_add((launched + q) as u32))).collect();
        for (q, program) in std::iter::once(e_program).chain(e_more.iter().copied()).enumerate() {
            let li = launched + q as u64;
            let di = li - ringed;
            let job = launch::Job { program, registers: e_registers, grid: e_grid, block: e_block, mark: Some((marks_va + marks[q].0, marks[q].1)), shared_bytes: e_shared, barriers: e_barriers, four_word_mark: t.stamps };
            let place = launch::Place { code_address: code_va + slot * slot_of[program], descriptor_address: descriptor_va + 0x100 * di, compute_class: generation.classes.compute, first_on_channel: li == 0, code_is_new: false };
            let prepared = launch::prepare(&job, &place).map_err(|e| format!("step {n}, {what}: {e}"))?;
            window.write(&mut io, descriptor + 0x100 * di, &prepared.descriptor).map_err(|e| format!("step {n}, {what}: {e}"))?;
            let bytes: Vec<u8> = prepared.commands.iter().flat_map(|w| w.to_le_bytes()).collect();
            if bytes.len() > 0x80 {
                return Err(format!("step {n}, {what}: the commands are {} bytes, more than the 128 their slot holds", bytes.len()));
            }
            window.write(&mut io, commands_at + 0x80 * (li % 512), &bytes).map_err(|e| format!("step {n}, {what}: {e}"))?;
            let entry = chanmem::gpfifo_entry(commands_va + 0x80 * (li % 512), prepared.commands.len() as u32).ok_or(format!("step {n}, {what}: the commands do not fit a GPFIFO entry"))?;
            window.write(&mut io, gr_gpfifo + 8 * (li % 512), &entry).map_err(|e| format!("step {n}, {what}: {e}"))?;
        }
        for at in &t.poison {
            window.write32(&mut io, *at, 0xDEAD_BEEF).map_err(|e| format!("step {n}, {what}: {e}"))?;
        }
        launched += group;
        let put = (launched % 512) as u32;
        window.write32(&mut io, gr_userd + chanmem::USERD_GP_PUT, put).map_err(|e| format!("step {n}, {what}: {e}"))?;
        chansubmit::ring_on(&mut io, gr.runlist, gr_chid);
        card.check().map_err(|e| format!("step {n}, {what}: {e}"))?;
        let began = Instant::now();
        let taken = chansubmit::wait_consumed(
            &mut || window.read32(&mut Registers(card), gr_userd + chanmem::USERD_GP_GET).map_err(|e| e.to_string()),
            &mut || began.elapsed().as_micros() as u64,
            put,
            if group > 8 { 900_000_000 } else { 2_000_000 },
        );
        let mut finished_all = false;
        let mut read: Vec<u32> = vec![0; t.expects.len()];
        let mut out_words: Vec<u32> = Vec::new();
        if taken.is_ok() {
            // The marks are written as the jobs end, in order: wait for the last, then see that all are there.
            loop {
                let last = window.read32(&mut io, marks_at + marks[marks.len() - 1].0).map_err(|e| format!("step {n}, {what}: {e}"))?;
                for (r, (offset, _)) in read.iter_mut().zip(&t.expects) {
                    *r = window.read32(&mut io, result + offset).map_err(|e| format!("step {n}, {what}: {e}"))?;
                }
                let values = read.iter().zip(&t.expects).all(|(r, (_, v))| r == v);
                if (last == marks[marks.len() - 1].1 && values) || began.elapsed().as_millis() >= if group > 8 { 900_000 } else { 60_000 } {
                    break;
                }
                if t.timed.is_none() {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
        }
        let took = began.elapsed();
        if taken.is_ok() {
            finished_all = true;
            for (at, mark) in &marks {
                if window.read32(&mut io, marks_at + at).map_err(|e| format!("step {n}, {what}: {e}"))? != *mark {
                    finished_all = false;
                }
            }
        }
        let mut right = finished_all && read.iter().zip(&t.expects).all(|(r, (_, v))| r == v);
        let mut detail: Vec<String> = t.expects.iter().zip(&read).map(|((offset, v), r)| format!("word {} reads {r:#010x}{}", offset / 4, if r == v { String::new() } else { format!(" (expected {v:#010x})") })).collect();
        if t.arrays && taken.is_ok() {
            // Give the last threads a moment after the mark, then read the whole array.
            std::thread::sleep(std::time::Duration::from_millis(50));
            for i in 0..COUNT as u64 {
                out_words.push(window.read32(&mut io, array_out + 4 * i).map_err(|e| format!("step {n}, {what}: {e}"))?);
            }
            let wrong: Vec<usize> = (0..COUNT as usize).filter(|&i| out_words[i] != 0xA000_0000u32.wrapping_add(i as u32 * 0x1_0001)).collect();
            right = right && wrong.is_empty();
            detail.push(format!("{} of {COUNT} words of out are a[i] + b[i]", COUNT as usize - wrong.len()));
            if let Some(&first) = wrong.first() {
                detail.push(format!("the first wrong one is out[{first}] = {:#010x} (expected {:#010x}); wrong indices: {}", out_words[first], 0xA000_0000u32.wrapping_add(first as u32 * 0x1_0001), wrong.iter().take(16).map(|i| i.to_string()).collect::<Vec<_>>().join(" ")));
            }
            log.say(&format!("  out[0..8]: {}", out_words.iter().take(8).map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")));
            log.say(&format!("  out[248..256]: {}", out_words.iter().skip(248).map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")));
        }
        if let (Some((at, expected)), true) = (&t.floats, taken.is_ok()) {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let mut got: Vec<u32> = Vec::with_capacity(expected.len());
            for i in 0..expected.len() as u64 {
                got.push(window.read32(&mut io, at + 4 * i).map_err(|e| format!("step {n}, {what}: {e}"))?);
            }
            let wrong: Vec<usize> = (0..expected.len()).filter(|&i| got[i] != expected[i]).collect();
            right = right && wrong.is_empty();
            detail.push(format!("{} of {} floats are bit for bit what the processor computes", expected.len() - wrong.len(), expected.len()));
            if let Some(&first) = wrong.first() {
                detail.push(format!("the first wrong one is element {first}: {:#010x} = {:e} (expected {:#010x} = {:e}); wrong elements: {}", got[first], f32::from_bits(got[first]), expected[first], f32::from_bits(expected[first]), wrong.iter().take(16).map(|i| i.to_string()).collect::<Vec<_>>().join(" ")));
            }
            log.say(&format!("  the first 6 results: {}", got.iter().take(6).map(|w| format!("{:e}", f32::from_bits(*w))).collect::<Vec<_>>().join(" ")));
            log.say(&format!("  the processor's:     {}", expected.iter().take(6).map(|w| format!("{:e}", f32::from_bits(*w))).collect::<Vec<_>>().join(" ")));
        }
        if let (Some(check), true) = (e_check, taken.is_ok()) {
            let mut reader = |at: u64| -> R<u32> { window.read32(&mut io, at).map_err(|e| format!("step {n}, {what}: {e}")) };
            let (ok, text) = check(&mut reader)?;
            right = right && ok;
            detail.push(text);
        }
        if let (true, Some(operations), true) = (t.stamps, t.timed, finished_all) {
            // Each mark is four words: the word asked for, then what the card adds. The last two
            // are taken as a 64-bit time in nanoseconds of the card's own clock; the first marks
            // are logged whole, so the reading can be judged.
            let mut stamps: Vec<u64> = Vec::with_capacity(marks.len());
            for (q, (at, _)) in marks.iter().enumerate() {
                let mut w = [0u32; 4];
                for (i, word) in w.iter_mut().enumerate() {
                    *word = window.read32(&mut io, marks_at + at + 4 * i as u64).map_err(|e| format!("step {n}, {what}: {e}"))?;
                }
                if q < 3 || q + 1 == marks.len() {
                    log.say(&format!("  mark {q}: {:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3]));
                }
                stamps.push(w[2] as u64 | (w[3] as u64) << 32);
            }
            let rising = stamps.windows(2).all(|p| p[1] > p[0]);
            let host_ms = took.as_secs_f64() * 1e3;
            if !rising || stamps[0] == 0 {
                let line = format!("{what}: THE MARKS HOLD NO RISING TIME (the card's clock could not be read this way); by the host's clock the {group} kernels took {host_ms:.3} ms in all = {:.3} teraflops", operations as f64 / took.as_secs_f64() / 1e12);
                log.say(&format!("  {line}"));
                speeds.push(line);
            } else {
                if stamps.len() == 1 {
                    log.say(&format!("  {what}: one launch; its mark's time on the card's clock: {} ns", stamps[0]));
                }
                if let (Some(warm), true) = (t.seconds, stamps.len() > 2) {
                    // The work done by time x: a launch's operations are counted as done evenly between
                    // the mark before it and its own. One-second windows after the warm-up, 60 at most.
                    let one = operations as f64 / group as f64;
                    let done = |x: f64| -> f64 {
                        let i = stamps.partition_point(|s| (*s as f64) <= x).clamp(1, stamps.len() - 1);
                        let (a, b) = (stamps[i - 1] as f64, stamps[i] as f64);
                        one * (i as f64 + ((x - a) / (b - a)).clamp(0.0, 1.0))
                    };
                    let start = stamps[0] as f64 + warm * 1e9;
                    let end = stamps[stamps.len() - 1] as f64;
                    let mut samples: Vec<f64> = Vec::new();
                    while samples.len() < 60 && start + (samples.len() as f64 + 1.0) * 1e9 <= end {
                        let a = start + samples.len() as f64 * 1e9;
                        samples.push((done(a + 1e9) - done(a)) / 1e12);
                    }
                    let whole = (end - stamps[0] as f64) / 1e9;
                    if samples.is_empty() {
                        let line = format!("{what}: STEADY STATE: the chain lasted only {whole:.1} s after its first launch: no one-second sample after {warm} s of warm-up");
                        log.say(&format!("  {line}"));
                        speeds.push(line);
                    } else {
                        let mut sorted = samples.clone();
                        sorted.sort_by(|x, y| x.total_cmp(y));
                        let median = sorted[(sorted.len() - 1) / 2];
                        let line = format!("{what}: STEADY STATE by the card's own clock: {} one-second samples after {warm} s of warm-up (the chain ran {whole:.1} s): median {median:.4} teraflops, lowest {:.4}, highest {:.4}; first sample at card time {:.0} ns, last sample ends at {:.0} ns{}", samples.len(), sorted[0], sorted[sorted.len() - 1], start, start + samples.len() as f64 * 1e9, if right { "" } else { " (BUT A RESULT IS WRONG: not a measurement)" });
                        log.say(&format!("  {line}"));
                        log.say(&format!("  the samples, teraflops: {}", samples.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" ")));
                        speeds.push(line);
                    }
                }
                // The time of a kernel: from the mark before it to its own. The first has no mark before it.
                let mut each: Vec<u64> = stamps.windows(2).map(|p| p[1] - p[0]).collect();
                if each.is_empty() {
                    each.push(0);
                }
                let span_ms = (stamps[stamps.len() - 1] - stamps[0]) as f64 / 1e6;
                each.sort_unstable();
                let pick = |f: f64| each[((each.len() - 1) as f64 * f).round() as usize] as f64 / 1e6;
                let one = operations as f64 / group as f64;
                let tf = |ms: f64| one / (ms / 1e3) / 1e12;
                if stamps.len() > 1 {
                    medians.insert(what, (pick(0.5), right));
                }
                let line = format!("{what}: by the card's own clock, {} kernels after the first: median {:.3} ms = {:.3} teraflops ({:.2} % of 29); fastest {:.3} ms ({:.3}), 10th percentile {:.3} ms, 90th {:.3} ms, slowest {:.3} ms ({:.3}); all {} in {span_ms:.3} ms on the card's clock, {host_ms:.3} ms on the host's from the doorbell{}", each.len(), pick(0.5), tf(pick(0.5)), tf(pick(0.5)) / 29.0 * 100.0, pick(0.0), tf(pick(0.0)), pick(0.1), pick(0.9), pick(1.0), tf(pick(1.0)), each.len(), if right { "" } else { " (BUT A RESULT IS WRONG: not a measurement)" });
                if stamps.len() > 1 {
                    log.say(&format!("  {line}"));
                    speeds.push(line);
                }
            }
        } else if let Some(operations) = t.timed {
            let seconds = took.as_secs_f64();
            let line = format!("{what}: {operations} floating-point operations in {:.3} ms = {:.3} teraflops{}", seconds * 1e3, operations as f64 / seconds / 1e12, if right { "; the results checked are the processor's" } else { " (BUT A RESULT IS WRONG OR THE JOB DID NOT FINISH: not a measurement)" });
            log.say(&format!("  {line}"));
            speeds.push(line);
        }
        let finished = began.elapsed();
        // The firmware's account of an exception comes up to a second after it.
        let heard = listen(&mut line, log, if right { 300 } else { 1500 });
        let stopped = heard.iter().any(|e| matches!(e, bootloop::Event::OsErrorLog(_)) || matches!(e, bootloop::Event::Other { function, .. } if *function == rpc::RC_TRIGGERED || *function == rpc::MMU_FAULT_QUEUED));
        if let Err(e) = &taken {
            log.say(&format!("  the card did NOT take the commands: {e}"));
        }
        let outcome = format!(
            "{what}: {}{}{}{}",
            if right && !stopped { "RIGHT" } else { "WRONG" },
            if finished_all { "; launched and finished" } else { "; did NOT finish" },
            if detail.is_empty() { String::new() } else { format!("; {}", detail.join("; ")) },
            if stopped { "; the card stopped the channel" } else { "" }
        );
        log.say(&format!("  after {} ms: {outcome}", finished.as_millis()));
        if right && !stopped {
            passed.insert(what);
        }
        outcomes.push((outcome, right && !stopped));
        if taken.is_err() || stopped {
            break;
        }
        // With --matmul20 a kernel that is not the processor's stops the run.
        if (matmul20 || champ || lossless_fix || scout || sniper) && !right {
            log.say("  STOPPED: the verification failed; nothing after it is run");
            break;
        }
    }
    log.say("  the outcome:");
    for (text, _) in &outcomes {
        log.say(&format!("    {text}"));
    }
    let tried = tries.len() - left_out;
    if outcomes.len() < tried {
        log.say(&format!("    ({} launch(es) not tried: the channel was stopped before them)", tried - outcomes.len()));
    }
    if decode || fed_decode || lossless_fix {
        log.say("  DECODE (matrix times vector, y = W x; a launch is one whole product; time between completion marks by the card's own clock, the median of the launches in the 60 s after 10 s of warm-up; bytes: the weights W only, x is not counted; 504 GB/s is the card's memory bandwidth):");
        log.say("  | kernel | time a product (median) | weights really loaded | weights uncompressed (effective) | teraflops (median) | time a product by counting | samples |");
        log.say("  |---|---|---|---|---|---|---|");
        for r in &decode_table {
            log.say(&format!("  {r}"));
        }
    }
    if stable || fed || lightning || lossless_one || lossless_fix {
        log.say("  BENCH_STABLE: every kernel verified against the processor, then run without a pause for 70 s of the card's clock; the first 10 s left out; a sample is one whole launch (the full kernel), timed between completion marks by the card's own clock; a multiply-add counts as two operations; 29.15 teraflops is the RTX 4070's nominal single-precision peak (5888 x 2 x 2475.4 MHz)");
        log.say("  | kernel | median teraflops | lowest | highest | samples | measured clock (cycle counter) | of 29.15 | of the peak at the measured clock | gladiators: real / effective teraflops |");
        log.say("  |---|---|---|---|---|---|---|---|---|");
        for r in &table {
            log.say(&format!("  {r}"));
        }
    }
    log.say("  the speeds (launch included; a result that is not the processor's is no measurement):");
    for text in &speeds {
        log.say(&format!("    {text}"));
    }
    let right = outcomes.iter().filter(|o| o.1).count();
    if right < tried {
        return Err(format!("step {n}: {right} of {tried} kernels did their work (see the outcome above)"));
    }
    log.say("VO'S OWN KERNELS RAN ON THE CARD: integers, floating point, and matrix products up to 4096 x 4096 whose checked elements are bit for bit what the processor computes, all assembled and launched by VO.");
    Ok(())
}

/// Whether the card looks as it does after power-on, before any firmware of VO's has run on it.
/// Only reads. The test (from what a card read as before its first FWSEC run, logs/hw/fwsec-run1.txt):
/// the protected region's end register (WPR2 HI) is zero, the GSP's RISC-V core is not running,
/// and the card's own start-up firmware has finished (GFW boot, trusted only when the privilege
/// mask beside it lets the host read it). This is a necessary test, not a proof that FWSEC can
/// run again: only running FWSEC proves that. The GFW boot register is in a part of the chip a
/// function reset may not reset, so on its own it does not show that a reset took place.
fn fresh(card: &Card, log: &mut Log) -> bool {
    let mut io = Registers(card);
    let (boot0, wpr2_lo, wpr2_hi, riscv, cpuctl, mask, gfw) = (io.read32(0), io.read32(0x1F_A824), io.read32(0x1F_A828), io.read32(0x11_1388), io.read32(0x11_0100), io.read32(0x11_8128), io.read32(0x11_8234));
    let unreadable = |v: u32| v >> 16 == 0xBADF;
    let alive = boot0 != 0 && boot0 != 0xFFFF_FFFF && !unreadable(boot0);
    let no_wpr2 = wpr2_hi == 0;
    let stopped = unreadable(riscv) || riscv & 0x80 == 0;
    let started = mask & 1 != 0 && gfw & 0xFF == 0xFF;
    log.say(&format!("  the card now: NV_PMC_BOOT_0 {boot0:#010x} ({}); WPR2 lo {wpr2_lo:#010x} hi {wpr2_hi:#010x} ({}); GSP RISC-V CPUCTL {riscv:#010x} ({}), GSP CPUCTL {cpuctl:#010x}; GFW boot {gfw:#010x} with privilege mask {mask:#010x} ({})",
        if alive { "the registers answer" } else { "THE REGISTERS DO NOT ANSWER" },
        if no_wpr2 { "no protected region" } else { "a protected region is set" },
        if stopped { "not running" } else { "running" },
        if started { "the card's own start-up firmware has finished" } else { "the card's own start-up firmware has NOT finished, or cannot be read" }));
    log.say(&format!("  mailboxes: GSP {:#010x} {:#010x}, SEC2 {:#010x} {:#010x}", io.read32(0x11_0040), io.read32(0x11_0044), io.read32(0x84_0040), io.read32(0x84_0044)));
    alive && no_wpr2 && stopped && started
}

/// The capabilities of a function's configuration space that a reset clears and VO puts back.
struct Saved {
    header: Vec<(u32, u32)>,   // command (first), cache line, the six address registers, the ROM address register, the interrupt line
    express: Vec<(u32, u32)>,  // PCI Express control registers: only their low halves are written back
    resizable: Vec<(u32, u32)>, // Resizable BAR control registers
    msi: Vec<(u32, u32)>,      // MSI address and data words, then its control word (first word of the capability)
    audio_bit: Option<u32>,    // NVIDIA's own register 0x488 (bit 25 lets the HD audio function show)
    pm: Option<u32>,
    pcie: Option<u32>,
}

/// Reads what must be put back, through `cfg`. Every list walk has a step limit.
fn save_config(cfg: &dyn Fn(u32) -> u32, nvidia_function_0: bool) -> Saved {
    let (mut pm, mut pcie, mut msi_at) = (None, None, None);
    let mut at = cfg(0x34) & 0xFC;
    for _ in 0..48 {
        if at == 0 {
            break;
        }
        let head = cfg(at);
        match head & 0xFF {
            0x01 => pm = Some(at),
            0x05 => msi_at = Some(at),
            0x10 => pcie = Some(at),
            _ => {}
        }
        at = (head >> 8) & 0xFC;
    }
    let header = [0x04u32, 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x30, 0x3C].iter().map(|a| (*a, cfg(*a))).collect();
    let express = pcie.map_or(Vec::new(), |p| [p + 0x08, p + 0x10, p + 0x28, p + 0x30].iter().map(|a| (*a, cfg(*a))).collect());
    let msi = msi_at.map_or(Vec::new(), |m| vec![(m + 4, cfg(m + 4)), (m + 8, cfg(m + 8)), (m + 12, cfg(m + 12)), (m, cfg(m))]);
    // The extended capabilities, from 0x100: the Resizable BAR capability (id 0x0015).
    let mut resizable = Vec::new();
    let mut at = 0x100u32;
    for _ in 0..64 {
        let head = cfg(at);
        if head == 0 || head == 0xFFFF_FFFF {
            break;
        }
        if head & 0xFFFF == 0x0015 {
            let count = ((cfg(at + 8) >> 5) & 7).clamp(1, 6);
            for i in 0..count {
                resizable.push((at + 8 + 8 * i, cfg(at + 8 + 8 * i)));
            }
        }
        at = head >> 20;
        if at < 0x100 {
            break;
        }
    }
    Saved { header, express, resizable, msi, audio_bit: nvidia_function_0.then(|| cfg(0x488)), pm, pcie }
}

/// Writes back what `save_config` read: sizes before addresses, addresses before the command
/// register. Status halves are written as zero (their bits clear when written as one).
fn restore_config(saved: &Saved, cfg: &dyn Fn(u32) -> u32, put: &dyn Fn(u32, u32)) {
    if let Some(v) = saved.audio_bit {
        if v & (1 << 25) != 0 && cfg(0x488) & (1 << 25) == 0 {
            put(0x488, cfg(0x488) | 1 << 25);
        }
    }
    for (a, v) in &saved.resizable {
        put(*a, *v);
    }
    for (a, v) in saved.header.iter().skip(1) {
        put(*a, *v);
    }
    for (a, v) in &saved.express {
        put(*a, *v & 0xFFFF);
    }
    for (i, (a, v)) in saved.msi.iter().enumerate() {
        put(*a, if i + 1 == saved.msi.len() { *v & 0xFFFF_0000 | cfg(*a) & 0xFFFF } else { *v });
    }
    put(0x04, saved.header[0].1 & 0xFFFF);
}

fn describe_saved(s: &Saved) -> String {
    let list = |v: &Vec<(u32, u32)>| v.iter().map(|(a, x)| format!("{a:#05x}={x:#010x}")).collect::<Vec<_>>().join(" ");
    format!("header {}; PCI Express {}; Resizable BAR {}; MSI {}; 0x488 {}", list(&s.header), list(&s.express), if s.resizable.is_empty() { "none".to_string() } else { list(&s.resizable) }, if s.msi.is_empty() { "none".to_string() } else { list(&s.msi) }, s.audio_bit.map_or("not read".to_string(), |v| format!("{v:#010x}")))
}

/// `vi0os card reset --method state|flr|pm|bus`: try to bring the card back to the state it
/// has after power-on, without restarting the machine. Nothing here touches the VBIOS or any
/// flash: only standard PCI configuration registers, each read first and put back.
///   flr: PCI Express Function Level Reset of the card's function 0 (device control bit 15), if the card says it can.
///   pm:  power state D3hot and back to D0 (a reset only if the card does not claim "no soft reset").
///   bus: a secondary bus reset from the bridge above the card (bridge control bit 6), which resets
///        both of the card's functions; what it clears in both is put back.
/// As far as is known (not from a source VO has), NVIDIA's own driver and nouveau do not rely on
/// flr or pm to clear the protected region on cards of this age, and a GPU reset there is a reset
/// from the bridge. So each method is an experiment, and its result is only what `fresh` reads
/// afterwards. Every wait has a limit. Returns whether the card looks fresh afterwards.
fn reset(card: &Card, log: &mut Log, method: &str) -> R<bool> {
    let cfg = |at: u32| card.config_read(at);
    let put = |at: u32, v: u32| card.config_write(at, v);
    let audio = |at: u32| card.word(OP_SIBLING_CONFIG_READ32, at);
    let audio_put = |at: u32, v: u32| card.put(OP_SIBLING_CONFIG_WRITE32, at, v as u64, &[]);
    let bridge = |at: u32| card.word(OP_BRIDGE_CONFIG_READ32, at);
    let id = cfg(0);
    log.say(&format!("VO: resetting the card without restarting the machine, method `{method}`; PCI id {id:#010x}. An experiment: its result is what the card reads afterwards."));
    let before = fresh(card, log);
    log.say(&format!("  looks fresh before: {}", if before { "yes" } else { "no" }));
    let saved = save_config(&cfg, true);
    card.check()?;
    let no_soft_reset = saved.pm.map(|p| cfg(p + 4) & 8 != 0);
    let flr_capable = saved.pcie.map(|p| cfg(p + 4) & (1 << 28) != 0);
    log.say(&format!("  power management: {}; PCI Express: {}",
        match (saved.pm, no_soft_reset) { (Some(p), Some(n)) => format!("at {p:#04x}, PMCSR {:#010x}, No_Soft_Reset {}", cfg(p + 4), if n { "1 (D3hot to D0 does NOT reset)" } else { "0 (D3hot to D0 resets the function)" }), _ => "none".to_string() },
        match (saved.pcie, flr_capable) { (Some(p), Some(f)) => format!("at {p:#04x}, device capabilities {:#010x}, Function Level Reset {}", cfg(p + 4), if f { "supported" } else { "NOT supported" }), _ => "none".to_string() }));
    log.say(&format!("  the card's function 0, saved: {}", describe_saved(&saved)));
    if method == "state" {
        return Ok(before);
    }
    // Everything a method needs is checked before anything is written.
    let mut saved_audio = None;
    let mut bridge_control = 0u32;
    match method {
        "flr" => {
            if flr_capable != Some(true) {
                return Err("the card does not say it supports Function Level Reset: nothing was written".to_string());
            }
        }
        "pm" => {
            if saved.pm.is_none() {
                return Err("the card has no power management capability: nothing was written".to_string());
            }
        }
        "bus" => {
            let head = bridge(0);
            let class = bridge(8);
            let buses = bridge(0x18);
            bridge_control = bridge(0x3C);
            if card.check().is_err() || head == 0xFFFF_FFFF || class >> 16 != 0x0604 || (buses >> 8) & 0xFF != card.info.bus {
                return Err(format!("VO's driver found no bridge above the card (it reads id {head:#010x}, class {class:#010x}, buses {buses:#010x}; the driver must be the build that knows the bridge): nothing was written"));
            }
            log.say(&format!("  the bridge above the card: id {head:#010x}, buses {buses:#010x} (secondary bus {}), bridge control word {bridge_control:#010x}", (buses >> 8) & 0xFF));
            let audio_id = audio(0);
            if audio_id != 0xFFFF_FFFF && audio_id & 0xFFFF == 0x10DE {
                let s = save_config(&audio, false);
                log.say(&format!("  the card's function 1 ({audio_id:#010x}), saved: {}", describe_saved(&s)));
                saved_audio = Some(s);
            } else {
                log.say(&format!("  the card shows no function 1 (id reads {audio_id:#010x})"));
            }
            card.check()?;
        }
        other => return Err(format!("no reset method `{other}`: state, flr, pm or bus; nothing was written")),
    }
    let command = saved.header[0].1 & 0xFFFF;
    // No new transfers from the card while it is reset (the status half is written as zero).
    put(0x04, command & !4);
    std::thread::sleep(std::time::Duration::from_millis(100));
    match method {
        "flr" => {
            let p = saved.pcie.unwrap_or(0);
            let began = Instant::now();
            while cfg(p + 8) & (1 << 21) != 0 && began.elapsed().as_millis() < 500 {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            log.say(&format!("  transactions pending: {}; writing Initiate Function Level Reset", if cfg(p + 8) & (1 << 21) != 0 { "STILL, after 500 ms" } else { "none" }));
            put(p + 8, cfg(p + 8) & 0xFFFF | 0x8000);
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        "pm" => {
            let p = saved.pm.unwrap_or(0);
            let pmcsr = cfg(p + 4) & 0xFFFF & !0x8000 & !3; // PME status (bit 15) written as zero
            log.say(&format!("  PMCSR {:#010x}: to D3hot, 50 ms, back to D0, 50 ms", cfg(p + 4)));
            put(p + 4, pmcsr | 3);
            std::thread::sleep(std::time::Duration::from_millis(50));
            put(p + 4, pmcsr);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        _ => {
            // Bridge control is the upper half of the word at 0x3C; bit 6 of it is the secondary bus reset.
            log.say("  the bridge: secondary bus reset on for 50 ms, then off; then 500 ms for the link");
            card.put(OP_BRIDGE_CONFIG_WRITE32, 0x3C, (bridge_control | 1 << 22) as u64, &[]);
            std::thread::sleep(std::time::Duration::from_millis(50));
            card.put(OP_BRIDGE_CONFIG_WRITE32, 0x3C, (bridge_control & !(1 << 22)) as u64, &[]);
            std::thread::sleep(std::time::Duration::from_millis(500));
            log.say(&format!("  the bridge control word now {:#010x}", bridge(0x3C)));
        }
    }
    // The card must answer its configuration space again.
    let began = Instant::now();
    while cfg(0) != id && began.elapsed().as_millis() < 3000 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let back = cfg(0);
    log.say(&format!("  configuration space after {} ms: id {back:#010x}; command {:#010x}, BAR0 {:#010x}", began.elapsed().as_millis(), cfg(0x04), cfg(0x10)));
    log.say(&format!("  the address registers were {} by the reset", if cfg(0x10) & !0xF == 0 { "cleared" } else { "kept" }));
    // Put back, whether or not the card answers (a write the card does not take does nothing).
    restore_config(&saved, &cfg, &put);
    if let Some(s) = &saved_audio {
        restore_config(s, &audio, &audio_put);
        log.say(&format!("  function 1 put back: id {:#010x}, command {:#010x}, BAR0 {:#010x}", audio(0), audio(0x04), audio(0x10)));
    }
    log.say(&format!("  function 0 put back: command {:#010x}, BAR0 {:#010x}, BAR1 {:#010x} {:#010x}", cfg(0x04), cfg(0x10), cfg(0x14), cfg(0x18)));
    if back != id {
        let _ = card.check();
        return Err(format!("the card does not answer its configuration space after the reset (id reads {back:#010x}); the saved registers were written back all the same"));
    }
    card.check()?;
    // The registers, then the card's own start-up firmware, each with a limit.
    let began = Instant::now();
    let mut io = Registers(card);
    loop {
        let (boot0, mask, gfw) = (io.read32(0), io.read32(0x11_8128), io.read32(0x11_8234));
        if boot0 != 0 && boot0 != 0xFFFF_FFFF && boot0 >> 16 != 0xBADF && mask & 1 != 0 && gfw & 0xFF == 0xFF {
            break;
        }
        if began.elapsed().as_millis() >= 8000 {
            log.say(&format!("  after 8 s: NV_PMC_BOOT_0 {boot0:#010x}, privilege mask {mask:#010x}, GFW boot {gfw:#010x}: not ready"));
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    log.say(&format!("  waited {} ms for the registers and the card's start-up firmware", began.elapsed().as_millis()));
    let _ = card.check();
    let after = fresh(card, log);
    log.say(&format!("RESULT: method `{method}`: looked fresh before: {}; LOOKS FRESH AFTER: {}", if before { "yes" } else { "no" }, if after { "YES" } else { "NO" }));
    Ok(after)
}

pub fn run(args: &[String]) -> R<()> {
    let card = Card::open()?;
    if args.first().map(String::as_str) == Some("reset") {
        let method = args.iter().position(|a| a == "--method").and_then(|i| args.get(i + 1)).map(String::as_str).unwrap_or("state");
        // Each try is added to the same file, so a script's several tries stay together.
        let mut log = Log::open(&format!("reset-{method}.txt"));
        return match reset(&card, &mut log, method) {
            Ok(true) => Ok(()),
            Ok(false) => Err("the card is not in its power-on state".to_string()),
            Err(e) => {
                log.say(&format!("STOPPED: {e}"));
                Err(e)
            }
        };
    }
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
