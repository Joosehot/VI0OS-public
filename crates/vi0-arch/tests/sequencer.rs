use vi0_arch::nvidia::Mmio;
use vi0_arch::sequencer::*;

fn event(bufsize: u32, count: u32, words: &[u32]) -> Vec<u8> {
    let mut v = Vec::new();
    for w in [bufsize, count].iter().chain(&[0u32; 8]).chain(words) {
        v.extend_from_slice(&w.to_le_bytes());
    }
    v
}

struct Zero;
impl Mmio for Zero {
    fn read32(&mut self, _: u32) -> u32 { 0 }
    fn write32(&mut self, _: u32, _: u32) {}
}

#[derive(Default)]
struct Fake { delays: Vec<u32> }
impl Host for Fake {
    fn delay_us(&mut self, micros: u32) { self.delays.push(micros); }
    fn reset_gsp_core(&mut self) {}
    fn start_gsp_core(&mut self) {}
    fn wait_for_gsp_halt(&mut self) -> bool { true }
    fn resume_gsp_core(&mut self) -> Result<(), u32> { Ok(()) }
}

#[test]
fn parses_the_cases() {
    assert_eq!(parse(&[]), Err(Error::Truncated { len: 0 }));
    assert_eq!(
        parse(&event(16, 4, &[0, 0x110040, 7, 5])),
        Ok(vec![Command::RegWrite { addr: 0x110040, value: 7 }, Command::CoreReset])
    );
    assert_eq!(parse(&event(16, 1, &[9])), Err(Error::UnknownOpcode { opcode: 9, offset: 40 }));
    assert_eq!(parse(&event(16, 2, &[2, 0x100])), Err(Error::PastBuffer { opcode: 2, offset: 40, end: 48 }));
    assert!(parse(&[0xFF; 64]).is_err());
}

#[test]
fn poll_times_out() {
    let mut host = Fake::default();
    let cmd = [Command::RegPoll { addr: 0x1180f8, mask: 1, value: 1, timeout_us: 20, error: 5 }];
    assert_eq!(
        run(&mut Zero, &mut host, &cmd, &mut [0; 8]),
        Err(Error::PollTimeout { register: 0x1180f8, mask: 1, wanted: 1, last: 0, error: 5 })
    );
    assert_eq!(host.delays, [10, 10]);
}
