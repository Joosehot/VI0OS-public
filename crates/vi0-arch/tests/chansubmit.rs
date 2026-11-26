use vi0_arch::chansubmit::*;
use vi0_arch::nvidia::Mmio;

struct Fake { writes: Vec<(u32, u32)> }
impl Mmio for Fake {
    fn read32(&mut self, _offset: u32) -> u32 { 0 }
    fn write32(&mut self, offset: u32, value: u32) {
        assert_eq!(offset, DOORBELL, "write outside the doorbell");
        self.writes.push((offset, value));
    }
}

#[test]
fn handles_and_doorbell() {
    assert_eq!(doorbell_handle_on(2, 5), 0x0002_0005);
    assert_eq!(doorbell_handle(7), 7);
    assert_eq!(USERMODE, 0x00BB_0000);
    assert_eq!(DOORBELL, 0x00BB_0090);
    let mut f = Fake { writes: Vec::new() };
    ring(&mut f, 3);
    assert_eq!(f.writes, vec![(0xBB0090, 3)]);
}

#[test]
fn consumed() {
    let mut gets = [0u32, 1, 4].into_iter();
    let mut t = 0u64;
    let r = wait_consumed(&mut || Ok(gets.next().unwrap_or(4)), &mut || { t += 10; t }, 4, 100);
    assert_eq!(r, Ok(30));
}

#[test]
fn timeout_and_stall_and_read_error() {
    let mut t = 0u64;
    let mut first = true;
    let mut clock = || { if first { first = false } else { t += 50 }; t };
    let r = wait_consumed(&mut || Ok(1), &mut clock, 4, 100);
    assert_eq!(r, Err(Error::Timeout { get: 1, put: 4, elapsed_us: 150 }));

    let r = wait_consumed(&mut || Ok(1), &mut || 0, 4, 100);
    assert_eq!(r, Err(Error::Stalled { get: 1, put: 4, reads: MAX_STALLED_READS }));

    let r = wait_consumed(&mut || Err("bus".to_string()), &mut || 0, 4, 100);
    assert!(matches!(r, Err(Error::Read { last_get: None, put: 4, .. })));
    if let Err(e) = r { assert!(!e.to_string().is_empty()); }
}
