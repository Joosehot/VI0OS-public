//! One compute launch as bytes and command words: the code, the QMD 03_00 descriptor
//! (with an optional completion mark) and the pushbuffer words, so the host only writes
//! them to the card and rings the doorbell. Fields from clc6c0qmd.h, methods from clc6c0.h.

use alloc::{format, vec::Vec, string::String};
use core::fmt;
use crate::pushbuf::Pusher;

/// NVC6C0_INVALIDATE_SHADER_CACHES (clc6c0.h). Fact (d), measured on the RTX 4070: code
/// written after a launch is not run until this method is sent with INSTRUCTION (bit 0) true.
pub const INVALIDATE_SHADER_CACHES: u32 = 0x021c;

/// What could not be prepared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DescriptorLength { len: usize },
    Address { address: u64 },
    EmptyProgram,
    ProgramLength { words: usize },
    NoExit { opcode: u32 },
    Qmd(crate::qmd::Error),
    Dispatch(crate::dispatch::Error),
    Push(crate::pushbuf::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::DescriptorLength { len } => write!(f, "descriptor is {len} bytes, a QMD 03_00 is {} bytes", crate::qmd::QMD_BYTES),
            Error::Address { address } => write!(f, "completion mark address {address:#x} does not fit 40 bits (32 lower + 8 upper)"),
            Error::EmptyProgram => write!(f, "the program has no instructions"),
            Error::ProgramLength { words } => write!(f, "program is {words} words, not a multiple of 4 (one instruction is 4 words)"),
            Error::NoExit { opcode } => write!(f, "program's last instruction has opcode {opcode:#05x}, not EXIT (0x94d)"),
            Error::Qmd(e) => write!(f, "launch descriptor: {e}"),
            Error::Dispatch(e) => write!(f, "launch commands: {e}"),
            Error::Push(e) => write!(f, "pushbuffer header: {e}"),
        }
    }
}

impl From<crate::qmd::Error> for Error {
    fn from(e: crate::qmd::Error) -> Error { Error::Qmd(e) }
}
impl From<crate::dispatch::Error> for Error {
    fn from(e: crate::dispatch::Error) -> Error { Error::Dispatch(e) }
}
impl From<crate::pushbuf::Error> for Error {
    fn from(e: crate::pushbuf::Error) -> Error { Error::Push(e) }
}

/// One kernel to launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job<'a> {
    /// The kernel's instruction words.
    pub program: &'a [u32],
    /// The descriptor's register count. Fact (c): highest register used + 1 + 2.
    pub registers: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Completion mark: address, word.
    pub mark: Option<(u64, u32)>,
    /// Shared memory one thread block needs, in bytes (0 if the kernel uses none).
    pub shared_bytes: u32,
    /// Block barriers the kernel uses: 1 for a kernel with `crate::sm70sync::bar`, 0 else.
    pub barriers: u8,
    /// The completion mark as four words instead of one (clc6c0qmd.h:
    /// RELEASE0_STRUCTURE_SIZE_SEMAPHORE_FOUR_WORDS): the card then writes 16 bytes at the
    /// mark's address, the word first. What the other three words hold (a time of the card's
    /// own clock is expected in the last two) is for the card to show: not in the sources VO has.
    pub four_word_mark: bool,
}

/// Where the launch goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub code_address: u64,
    pub descriptor_address: u64,
    pub compute_class: u32,
    /// Nothing has been launched on this channel yet.
    pub first_on_channel: bool,
    /// The code at code_address was written after an earlier launch on this channel.
    pub code_is_new: bool,
}

/// What the host writes: code and descriptor to memory, commands to the pushbuffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub code: Vec<u8>,
    pub descriptor: Vec<u8>,
    pub commands: Vec<u32>,
}

/// Writes `v` into MW(hi:lo) of little-endian descriptor bytes, replacing those bits only.
fn put(q: &mut [u8], hi: u32, lo: u32, v: u64) {
    for b in lo..=hi {
        let (byte, bit) = ((b / 8) as usize, b % 8);
        q[byte] &= !(1 << bit);
        q[byte] |= (((v >> (b - lo)) & 1) as u8) << bit;
    }
}

/// Fact (e), measured: with these QMDV03_00 fields the card writes `payload` at `address`
/// when the job is done. RELEASE0_ADDRESS_LOWER MW(799:768), _UPPER MW(807:800),
/// RELEASE0_ENABLE MW(823:823) = TRUE, RELEASE0_STRUCTURE_SIZE MW(831:830) = ONE_WORD (1),
/// RELEASE0_PAYLOAD_LOWER MW(863:832). No other bits are touched.
pub fn completion_mark(qmd: &mut [u8], address: u64, payload: u32) -> Result<(), Error> {
    if qmd.len() != crate::qmd::QMD_BYTES {
        return Err(Error::DescriptorLength { len: qmd.len() });
    }
    if address >> 40 != 0 {
        return Err(Error::Address { address });
    }
    put(qmd, 799, 768, address & 0xFFFF_FFFF);
    put(qmd, 807, 800, address >> 32);
    put(qmd, 823, 823, 1);
    put(qmd, 831, 830, 1);
    put(qmd, 863, 832, payload.into());
    Ok(())
}

/// Fact (d): INVALIDATE_SHADER_CACHES on the compute subchannel, only INSTRUCTION (0:0) true.
pub fn invalidate_code_words() -> Result<Vec<u32>, Error> {
    let mut p = Pusher::new();
    p.methods(crate::dispatch::SUBCHANNEL_COMPUTE, INVALIDATE_SHADER_CACHES, &[1])?;
    Ok(p.words().to_vec())
}

/// Code bytes, descriptor (qmd::build, then the completion mark) and commands: init words
/// if first on the channel, invalidate words if the code is new, then the launch words.
pub fn prepare(job: &Job, place: &Place) -> Result<Prepared, Error> {
    let prog = job.program;
    if prog.is_empty() {
        return Err(Error::EmptyProgram);
    }
    if prog.len() % 4 != 0 {
        return Err(Error::ProgramLength { words: prog.len() });
    }
    let opcode = prog[prog.len() - 4] & 0xFFF;
    if opcode != crate::sm70::exit()[0] & 0xFFF {
        return Err(Error::NoExit { opcode });
    }
    let launch = crate::qmd::Launch {
        program_address: place.code_address,
        grid: job.grid,
        block: job.block,
        registers: job.registers,
        shared_bytes: job.shared_bytes,
        barriers: job.barriers,
        ..Default::default()
    };
    let mut descriptor = crate::qmd::build(&launch)?;
    if let Some((address, word)) = job.mark {
        completion_mark(&mut descriptor, address, word)?;
        if job.four_word_mark {
            put(&mut descriptor, 831, 830, 0);
        }
    }
    let mut commands = Vec::new();
    if place.first_on_channel {
        commands.extend(crate::dispatch::init_words(place.compute_class)?);
    }
    if place.code_is_new {
        commands.extend(invalidate_code_words()?);
    }
    commands.extend(crate::dispatch::launch_words(place.descriptor_address)?);
    Ok(Prepared { code: crate::sm70::code_bytes(prog), descriptor, commands })
}

/// Plain log lines: code size, descriptor fields, commands.
pub fn describe(prepared: &Prepared) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!("code {} bytes, {} instructions", prepared.code.len(), prepared.code.len() / 16));
    out.extend(crate::qmd::describe(&prepared.descriptor));
    out.push(format!("commands {} words", prepared.commands.len()));
    out.extend(crate::dispatch::describe(&prepared.commands));
    out
}
