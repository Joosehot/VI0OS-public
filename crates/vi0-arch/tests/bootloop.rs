use vi0_arch::bootloop::*;
use vi0_arch::{falcon, gspfw, msgq, nvidia::Mmio, rpc, sequencer};

struct Io;
impl Mmio for Io {
    fn read32(&mut self, _: u32) -> u32 { 0 }
    fn write32(&mut self, o: u32, _: u32) { panic!("unexpected write {o:#x}") }
}
struct H { shared: Vec<u8>, doorbells: u32, now: u64 }
impl sequencer::Host for H {
    fn delay_us(&mut self, _: u32) {}
    fn reset_gsp_core(&mut self) -> Result<(), falcon::Error> { Ok(()) }
    fn start_gsp_core(&mut self) {}
    fn wait_for_gsp_halt(&mut self) -> bool { true }
    fn resume_gsp_core(&mut self) -> Result<(), u32> { Ok(()) }
}
impl Host for H {
    fn shared(&mut self) -> &mut [u8] { &mut self.shared }
    fn doorbell(&mut self) { self.doorbells += 1 }
    fn micros(&mut self) -> u64 { self.now += 100; self.now }
}
fn setup() -> (Boot, H, gspfw::SharedLayout) {
    let l = gspfw::shared_layout(0x40000).unwrap();
    (Boot::new(&l), H { shared: vec![0; l.total_bytes as usize], doorbells: 0, now: 0 }, l)
}
fn rd(b: &[u8], at: usize) -> u32 { u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) }

#[test]
fn sends_and_receives() {
    let (mut b, mut h, l) = setup();
    assert_eq!(b.send(&mut h, rpc::GSP_SET_SYSTEM_INFO, &[0u8; 8]), Ok(0));
    assert_eq!((rd(&h.shared, 0x1010), h.doorbells), (1, 1));
    assert_eq!(b.send(&mut h, rpc::SET_REGISTRY, &[1, 2, 3]), Ok(1));
    assert_eq!(b.step(&mut Io, &mut h), Ok(None));
    let s = l.stat_queue_offset as usize;
    let mut page = vec![0u8; msgq::PAGE];
    page[40..44].copy_from_slice(&1u32.to_le_bytes());
    let mut m = rpc::encode(rpc::GSP_INIT_DONE, 0, &[]);
    // The firmware's messages carry result 0; encode fills in the host's 0xFFFFFFFF.
    m[16..24].fill(0);
    page[48..48 + m.len()].copy_from_slice(&m);
    let c = msgq::checksum(&page);
    page[32..36].copy_from_slice(&c.to_le_bytes());
    h.shared[s + 0x1000..s + 0x2000].copy_from_slice(&page);
    h.shared[s + 16..s + 20].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(b.step(&mut Io, &mut h), Ok(Some(Event::InitDone)));
}

#[test]
fn times_out_with_pointers() {
    let (mut b, mut h, _) = setup();
    match b.run(&mut Io, &mut h, &[0u8; 8], &[0u8; 8], 1000) {
        Err(Error::Timeout { events, pointers, .. }) => {
            assert!(events.is_empty());
            assert_eq!(pointers, Pointers { cmd_write: 2, cmd_read: 0, stat_write: 0, stat_read: 0 });
        }
        other => panic!("{other:?}"),
    }
}
