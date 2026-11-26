use std::collections::HashMap;
use vi0_arch::gspcore::*;
use vi0_arch::{falcon::Clock, nvidia::Mmio};

#[derive(Default)]
struct Card { regs: HashMap<u32, u32>, writes: Vec<(u32, u32)> }
impl Mmio for Card {
    fn read32(&mut self, o: u32) -> u32 { *self.regs.get(&o).unwrap_or(&0) }
    fn write32(&mut self, o: u32, v: u32) { self.writes.push((o, v)); self.regs.insert(o, v); }
}
struct Step(u64);
impl Clock for Step { fn micros(&mut self) -> u64 { self.0 += 1000; self.0 } }
/// Moves once, then stops.
struct Once(bool);
impl Clock for Once { fn micros(&mut self) -> u64 { if self.0 { 5 } else { self.0 = true; 0 } } }

#[test]
fn mailboxes_and_doorbell() {
    let mut c = Card::default();
    set_libos_address(&mut c, 0x0000_0012_3456_7000);
    assert_eq!(c.writes, [(0x110040, 0x3456_7000), (0x110044, 0x12)]);
    let mut c = Card::default();
    ring_doorbell(&mut c);
    assert_eq!(c.writes, [(0x110C00, 0)]);
}

#[test]
fn running_and_not() {
    let mut c = Card::default();
    c.regs.insert(0x111388, 0x80);
    assert_eq!(wait_running(&mut c, &mut Step(0)), Ok(()));
    let mut c = Card::default();
    c.regs.extend([(0x110100, 0x10), (0x110040, 0xDEAD), (0x110044, 1)]);
    match wait_running(&mut c, &mut Step(0)) {
        Err(Error::NotRunning { riscv_cpuctl: 0, cpuctl: 0x10, mailbox0: 0xDEAD, mailbox1: 1, waited }) => {
            assert!(waited.micros >= 2_000_000)
        }
        other => panic!("{other:?}"),
    }
    assert!(c.writes.is_empty());
}

#[test]
fn pri_error_is_not_running() {
    let mut c = Card::default();
    c.regs.insert(0x111388, 0xBADF_0080);
    assert!(matches!(wait_running(&mut c, &mut Step(0)), Err(Error::NotRunning { riscv_cpuctl: 0xBADF_0080, .. })));
}

#[test]
fn stalled_clock_ends_the_wait() {
    let mut c = Card::default();
    assert!(matches!(wait_running(&mut c, &mut Once(false)), Err(Error::NotRunning { .. })));
}

#[test]
fn reset_refuses_an_unreadable_bcr_ctrl() {
    for bad in [0xFFFF_FFFFu32, 0xBADF_1100] {
        let mut c = Card::default();
        // HWCFG2: reset ready, memory cleared.
        c.regs.insert(0x1100F4, 0x8000_0000);
        c.regs.insert(0x111668, bad);
        match reset_to_riscv(&mut c, &mut Step(0)) {
            Err(Error::Unreadable { register: 0x111668, value }) => assert_eq!(value, bad),
            other => panic!("{other:?}"),
        }
        assert!(!c.writes.iter().any(|(o, _)| *o == 0x111668));
        let e = Error::Unreadable { register: 0x111668, value: bad };
        assert!(e.to_string().contains("reset to RISC-V"));
    }
}

#[test]
fn describe_reads_only() {
    let mut c = Card::default();
    c.regs.insert(0x111388, 0xBADF5040);
    let lines = describe(&mut c);
    assert!(lines.iter().any(|l| l.contains("not readable by the host") && l.contains("0xbadf5040")));
    assert!(c.writes.is_empty());
}

#[test]
fn describe_all_ones_is_not_readable() {
    let mut c = Card::default();
    c.regs.insert(0x111668, 0xFFFF_FFFF);
    let lines = describe(&mut c);
    let line = lines.iter().find(|l| l.contains("BCR_CTRL")).unwrap();
    assert!(line.contains("not readable by the host") && line.contains("0xffffffff"));
    assert!(!line.contains("core selected"));
    assert!(c.writes.is_empty());
}
