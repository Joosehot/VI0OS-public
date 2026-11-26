//! The GSP processor around the booter: the reset into RISC-V mode and the libos
//! address before it (nouveau `ga102_gsp_reset`, `tu102_gsp_oneinit`), the check
//! that GSP-RM's RISC-V core runs after it (`r535_gsp_init` with
//! `ga102_flcn_riscv_active`), and the doorbell of `r535_gsp_cmdq_push`.

use alloc::{format, string::String, vec::Vec};
use core::fmt;
use crate::falcon::{self, Clock, Falcon, Waited, BCR_CTRL, CPUCTL, HWCFG2, MAILBOX0, MAILBOX1};
use crate::nvidia::Mmio;

/// The RISC-V core's CPUCTL in the second register block (addr2 0x1000 + 0x388).
pub const RISCV_CPUCTL: u32 = 0x1388;
/// Bit 7: the RISC-V core is active (`ga102_flcn_riscv_active`).
pub const RISCV_CPUCTL_ACTIVE: u32 = 1 << 7;
/// The bits `ga102_gsp_reset` sets in BCR_CTRL: boot the RISC-V core.
pub const BCR_CTRL_RISCV_BOOT: u32 = 0x0000_0111;
/// Written with 0 after a command is queued (`r535_gsp_cmdq_push`).
pub const DOORBELL: u32 = 0xC00;
/// How long GSP-RM's core may take to show it runs.
pub const RUNNING_US: u64 = 2_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Reset(falcon::Error),
    Unreadable { register: u32, value: u32 },
    NotRunning { riscv_cpuctl: u32, cpuctl: u32, mailbox0: u32, mailbox1: u32, waited: Waited },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Reset(e) => write!(f, "GSP step reset to RISC-V: {e}"),
            Error::Unreadable { register, value } => write!(
                f,
                "GSP step reset to RISC-V: register {register:#x} is not readable by the host ({value:#010x}), so BCR_CTRL was not written"
            ),
            Error::NotRunning { riscv_cpuctl, cpuctl, mailbox0, mailbox1, waited } => write!(
                f,
                "GSP step RISC-V running: the RISC-V core is not active after {waited}: RISC-V CPUCTL reads {riscv_cpuctl:#010x} (bit 7 must set), CPUCTL {cpuctl:#010x}, mailboxes {mailbox0:#010x} {mailbox1:#010x}"
            ),
        }
    }
}

fn rd(io: &mut impl Mmio, reg: u32) -> u32 {
    io.read32(Falcon::GSP.0 + reg)
}

fn wr(io: &mut impl Mmio, reg: u32, value: u32) {
    io.write32(Falcon::GSP.0 + reg, value)
}

/// A read the host could not make: all ones, or a PRI error (0xBADFxxxx).
fn unreadable(v: u32) -> bool {
    v == 0xFFFF_FFFF || v & 0xFFFF_0000 == 0xBADF_0000
}

/// `ga102_gsp_reset`: the engine reset, then BCR_CTRL |= 0x111 so the RISC-V core boots.
pub fn reset_to_riscv(io: &mut impl Mmio, clock: &mut impl Clock) -> Result<(), Error> {
    Falcon::GSP.reset_engine(io, clock, 1).map_err(Error::Reset)?;
    let v = rd(io, BCR_CTRL);
    if unreadable(v) {
        return Err(Error::Unreadable { register: Falcon::GSP.0 + BCR_CTRL, value: v });
    }
    wr(io, BCR_CTRL, v | BCR_CTRL_RISCV_BOOT);
    Ok(())
}

/// Where the libos arguments are: GSP mailbox 0 (low half) and 1 (high half).
pub fn set_libos_address(io: &mut impl Mmio, address: u64) {
    wr(io, MAILBOX0, address as u32);
    wr(io, MAILBOX1, (address >> 32) as u32);
}

/// Waits for RISC-V CPUCTL bit 7, as `r535_gsp_init` checks after the booter.
pub fn wait_running(io: &mut impl Mmio, clock: &mut impl Clock) -> Result<(), Error> {
    let start = clock.micros();
    let mut reads = 0u32;
    let mut last = start;
    let mut still = 0u32;
    loop {
        let now = clock.micros();
        let micros = now.saturating_sub(start);
        if now != last {
            last = now;
            still = 0;
        }
        let v = rd(io, RISCV_CPUCTL);
        reads = reads.saturating_add(1);
        still = still.saturating_add(1);
        if v & RISCV_CPUCTL_ACTIVE != 0 && !unreadable(v) {
            return Ok(());
        }
        if micros >= RUNNING_US || still >= falcon::STUCK_READS {
            let cpuctl = rd(io, CPUCTL);
            let (mailbox0, mailbox1) = (rd(io, MAILBOX0), rd(io, MAILBOX1));
            return Err(Error::NotRunning { riscv_cpuctl: v, cpuctl, mailbox0, mailbox1, waited: Waited { micros, reads } });
        }
    }
}

/// Tells GSP-RM a command was queued (`r535_gsp_cmdq_push`).
pub fn ring_doorbell(io: &mut impl Mmio) {
    wr(io, DOORBELL, 0);
}

/// Plain lines of the GSP's state, from reads only.
pub fn describe(io: &mut impl Mmio) -> Vec<String> {
    let regs: [(u32, &str, fn(u32) -> String); 6] = [
        (HWCFG2, "HWCFG2", |v| format!("RISC-V core {}, memory {}", if v & (1 << 10) != 0 { "present" } else { "absent" }, if v & (1 << 12) != 0 { "being cleared" } else { "cleared" })),
        (CPUCTL, "CPUCTL", |v| format!("Falcon core {}", if v & (1 << 4) != 0 { "halted" } else { "not halted" })),
        (BCR_CTRL, "BCR_CTRL", |v| format!("{} core selected", if v & (1 << 4) != 0 { "RISC-V" } else { "Falcon" })),
        (RISCV_CPUCTL, "RISC-V CPUCTL", |v| format!("RISC-V core {}", if v & RISCV_CPUCTL_ACTIVE != 0 { "active" } else { "not active" })),
        (MAILBOX0, "mailbox 0", |_| String::new()),
        (MAILBOX1, "mailbox 1", |_| String::new()),
    ];
    regs.iter()
        .map(|(reg, name, decode)| {
            let v = rd(io, *reg);
            if unreadable(v) {
                format!("GSP {name} ({:#x}): not readable by the host ({v:#010x})", Falcon::GSP.0 + reg)
            } else {
                let d = decode(v);
                let sep = if d.is_empty() { "" } else { ": " };
                format!("GSP {name} ({:#x}) = {v:#010x}{sep}{d}", Falcon::GSP.0 + reg)
            }
        })
        .collect()
}
