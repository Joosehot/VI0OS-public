//! The CPU sequencer: a small program of register accesses GSP-RM sends in its
//! GSP_RUN_CPU_SEQUENCER event during boot, which the host runs. Layouts from
//! nouveau `nvrm/gsp.h` (`rpc_run_cpu_sequencer_v17_00`, `GSP_SEQUENCER_BUFFER_CMD`);
//! the steps as `r535_gsp_msg_run_cpu_sequencer` (`rm/r535/gsp.c`) takes them.

use alloc::vec::Vec;
use core::fmt;
use crate::nvidia::{self, Mmio};

/// What was wrong with a sequencer program, or what failed while running it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The event is shorter than the 40-byte header.
    Truncated { len: usize },
    /// cmdIndex says `words` command words, more than the `len`-byte event holds.
    ShortProgram { words: u32, len: usize },
    UnknownOpcode { opcode: u32, offset: usize },
    /// The command at `offset` needs more words than the buffer has up to `end`.
    PastBuffer { opcode: u32, offset: usize, end: usize },
    PollTimeout { register: u32, mask: u32, wanted: u32, last: u32, error: u32 },
    StoreIndex { index: u32, slots: usize },
    HaltTimeout,
    ResumeFailed { code: u32 },
    /// The GSP falcon reset asked for by a CORE_RESET command failed.
    ResetFailed(crate::falcon::Error),
    /// The program writes the VBIOS window or a ROM control register; nothing was run.
    ForbiddenWrite { addr: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated { len } => write!(f, "the sequencer event is {len} bytes, its header alone is {HEADER_LEN}"),
            Error::ShortProgram { words, len } => {
                write!(f, "the sequencer program says {words} command words, but the {len}-byte event does not hold them")
            }
            Error::UnknownOpcode { opcode, offset } => write!(f, "unknown sequencer opcode {opcode:#x} at offset {offset:#x}"),
            Error::PastBuffer { opcode, offset, end } => {
                write!(f, "sequencer command {opcode:#x} at offset {offset:#x} runs past the buffer's end at {end:#x}")
            }
            Error::PollTimeout { register, mask, wanted, last, error } => write!(
                f,
                "register {register:#x} masked with {mask:#010x} never became {wanted:#010x} (last read {last:#010x}, error code {error:#x})"
            ),
            Error::StoreIndex { index, slots } => write!(f, "register store slot {index} does not exist, there are {slots}"),
            Error::HaltTimeout => write!(f, "the GSP core did not halt in time"),
            Error::ResumeFailed { code } => write!(f, "resuming the GSP core failed with code {code:#x}"),
            Error::ResetFailed(e) => write!(f, "the sequencer's GSP falcon reset failed: {e:?}"),
            Error::ForbiddenWrite { addr } => write!(
                f,
                "the sequencer program writes register {addr:#x}, which is the VBIOS or a ROM control register; nothing was run"
            ),
        }
    }
}

/// bufferSizeDWord, cmdIndex and regSaveArea[8] come before the commands.
pub const HEADER_LEN: usize = 40;
/// The poll timeout nouveau uses when the command gives none.
pub const DEFAULT_POLL_US: u32 = 4_000_000;
pub const POLL_STEP_US: u32 = 10;

/// The expansion-ROM register (PCI configuration 0x30) in the card's mirror at 0x88000.
const PCI_MIRROR_EXPANSION_ROM: u32 = 0x8_8030;

/// What the commands ask of the host beyond register accesses.
pub trait Host {
    fn delay_us(&mut self, micros: u32);
    /// Reset the GSP falcon (nouveau: falcon reset, then 0x624 bit 7 set, 0x10c cleared);
    /// Err with the falcon error when its reset-ready or scrub wait fails.
    fn reset_gsp_core(&mut self) -> Result<(), crate::falcon::Error>;
    /// Start the GSP core (CPUCTL 0x100, or its alias 0x130 when bit 6 is set).
    fn start_gsp_core(&mut self);
    /// Wait until CPUCTL reports halted; false when it did not in time.
    fn wait_for_gsp_halt(&mut self) -> bool;
    /// Reset the GSP, hand it the libos arguments, run SEC2 and check its mailbox;
    /// Err with the failure code.
    fn resume_gsp_core(&mut self) -> Result<(), u32>;
}

/// One sequencer command (`GSP_SEQ_BUF_OPCODE_*` with its payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    RegWrite { addr: u32, value: u32 },
    RegModify { addr: u32, mask: u32, value: u32 },
    RegPoll { addr: u32, mask: u32, value: u32, timeout_us: u32, error: u32 },
    DelayUs { micros: u32 },
    RegStore { addr: u32, index: u32 },
    CoreReset,
    CoreStart,
    CoreWaitForHalt,
    CoreResume,
}

impl Command {
    pub fn opcode(&self) -> u32 {
        match self {
            Command::RegWrite { .. } => 0,
            Command::RegModify { .. } => 1,
            Command::RegPoll { .. } => 2,
            Command::DelayUs { .. } => 3,
            Command::RegStore { .. } => 4,
            Command::CoreReset => 5,
            Command::CoreStart => 6,
            Command::CoreWaitForHalt => 7,
            Command::CoreResume => 8,
        }
    }
}

fn rd32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// True when a 32-bit write at `addr` touches `len` bytes from `lo`.
fn overlaps(addr: u32, lo: u32, len: u32) -> bool {
    (addr as u64) < lo as u64 + len as u64 && addr as u64 + 4 > lo as u64
}

/// True when a write at `addr` would reach the VBIOS window or a ROM control register.
fn writes_rom(addr: u32) -> bool {
    overlaps(addr, nvidia::PROM, nvidia::PROM_LEN as u32)
        || overlaps(addr, nvidia::ROM_SHADOW, 4)
        || overlaps(addr, PCI_MIRROR_EXPANSION_ROM, 4)
}

/// Parses the event's payload into its commands, `cmdIndex` words of them.
pub fn parse(event: &[u8]) -> Result<Vec<Command>, Error> {
    let count = rd32(event, 4).filter(|_| event.len() >= HEADER_LEN).ok_or(Error::Truncated { len: event.len() })?;
    let wanted = (HEADER_LEN as u64).saturating_add(4 * count as u64);
    if wanted > event.len() as u64 {
        return Err(Error::ShortProgram { words: count, len: event.len() });
    }
    let end = wanted as usize;
    let mut out = Vec::new();
    let mut at = HEADER_LEN;
    while at < end {
        let opcode = rd32(event, at).ok_or(Error::PastBuffer { opcode: 0, offset: at, end })?;
        let words = match opcode {
            0 | 4 => 2,
            1 => 3,
            2 => 5,
            3 => 1,
            5..=8 => 0,
            _ => return Err(Error::UnknownOpcode { opcode, offset: at }),
        };
        if at + 4 + 4 * words > end {
            return Err(Error::PastBuffer { opcode, offset: at, end });
        }
        let w = |i: usize| rd32(event, at + 4 + 4 * i).unwrap_or(0);
        out.push(match opcode {
            0 => Command::RegWrite { addr: w(0), value: w(1) },
            1 => Command::RegModify { addr: w(0), mask: w(1), value: w(2) },
            2 => Command::RegPoll { addr: w(0), mask: w(1), value: w(2), timeout_us: w(3), error: w(4) },
            3 => Command::DelayUs { micros: w(0) },
            4 => Command::RegStore { addr: w(0), index: w(1) },
            5 => Command::CoreReset,
            6 => Command::CoreStart,
            7 => Command::CoreWaitForHalt,
            _ => Command::CoreResume,
        });
        at += 4 + 4 * words;
    }
    Ok(out)
}

/// Runs the commands in order; `registers` is the register save area.
/// A program that writes the VBIOS or a ROM control register is refused before any command runs.
pub fn run(io: &mut impl Mmio, host: &mut impl Host, commands: &[Command], registers: &mut [u32]) -> Result<(), Error> {
    for c in commands {
        match *c {
            Command::RegWrite { addr, .. } | Command::RegModify { addr, .. } if writes_rom(addr) => {
                return Err(Error::ForbiddenWrite { addr });
            }
            _ => {}
        }
    }
    for c in commands {
        match *c {
            Command::RegWrite { addr, value } => io.write32(addr, value),
            Command::RegModify { addr, mask, value } => {
                let old = io.read32(addr);
                io.write32(addr, (old & !mask) | value);
            }
            Command::RegPoll { addr, mask, value, timeout_us, error } => {
                let timeout = if timeout_us == 0 { DEFAULT_POLL_US } else { timeout_us };
                io.read32(addr);
                let mut elapsed = 0u32;
                loop {
                    let last = io.read32(addr);
                    if last & mask == value {
                        break;
                    }
                    if elapsed >= timeout {
                        return Err(Error::PollTimeout { register: addr, mask, wanted: value, last, error });
                    }
                    let step = POLL_STEP_US.min(timeout - elapsed);
                    host.delay_us(step);
                    elapsed += step;
                }
            }
            Command::DelayUs { micros } => host.delay_us(micros),
            Command::RegStore { addr, index } => {
                let slots = registers.len();
                let slot = registers.get_mut(index as usize).ok_or(Error::StoreIndex { index, slots })?;
                *slot = io.read32(addr);
            }
            Command::CoreReset => host.reset_gsp_core().map_err(Error::ResetFailed)?,
            Command::CoreStart => host.start_gsp_core(),
            Command::CoreWaitForHalt => {
                if !host.wait_for_gsp_halt() {
                    return Err(Error::HaltTimeout);
                }
            }
            Command::CoreResume => host.resume_gsp_core().map_err(|code| Error::ResumeFailed { code })?,
        }
    }
    Ok(())
}
