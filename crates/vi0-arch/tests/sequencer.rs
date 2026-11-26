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
    fn write32(&mut self, o: u32, _: u32) { assert!(!(0x30_0000..0x40_0000).contains(&o) && o != 0x8_8050 && o != 0x8_8030) }
}

#[derive(Default)]
struct Fake { delays: Vec<u32>, resets: u32, starts: u32, reset_error: Option<vi0_arch::falcon::Error> }
impl Host for Fake {
    fn delay_us(&mut self, micros: u32) { self.delays.push(micros); }
    fn reset_gsp_core(&mut self) -> Result<(), vi0_arch::falcon::Error> {
        self.resets += 1;
        match self.reset_error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
    fn start_gsp_core(&mut self) { self.starts += 1; }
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
    assert_eq!(parse(&event(16, 8, &[0, 1])), Err(Error::ShortProgram { words: 8, len: 48 }));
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

#[test]
fn core_reset_runs_and_continues_on_success() {
    let mut host = Fake::default();
    let cmds = [Command::CoreReset, Command::CoreStart];
    assert_eq!(run(&mut Zero, &mut host, &cmds, &mut [0; 8]), Ok(()));
    assert_eq!(host.resets, 1);
    assert_eq!(host.starts, 1);
}

#[test]
fn refuses_rom_writes_before_running() {
    let mut host = Fake::default();
    let cmds = [Command::DelayUs { micros: 1 }, Command::RegWrite { addr: 0x30_0000, value: 0 }];
    assert_eq!(run(&mut Zero, &mut host, &cmds, &mut [0; 8]), Err(Error::ForbiddenWrite { addr: 0x30_0000 }));
    assert!(host.delays.is_empty());
    let cmds = [Command::RegModify { addr: 0x8_8050, mask: 1, value: 0 }];
    assert_eq!(run(&mut Zero, &mut host, &cmds, &mut [0; 8]), Err(Error::ForbiddenWrite { addr: 0x8_8050 }));
    let cmds = [Command::RegWrite { addr: 0x8_8030, value: 1 }];
    assert_eq!(run(&mut Zero, &mut host, &cmds, &mut [0; 8]), Err(Error::ForbiddenWrite { addr: 0x8_8030 }));
    let cmds = [Command::RegWrite { addr: 0x2F_FFFE, value: 1 }];
    assert_eq!(run(&mut Zero, &mut host, &cmds, &mut [0; 8]), Err(Error::ForbiddenWrite { addr: 0x2F_FFFE }));
}
