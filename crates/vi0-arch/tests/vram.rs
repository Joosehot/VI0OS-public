use vi0_arch::nvidia::Mmio;
use vi0_arch::vram::*;

#[derive(Default)]
struct Fake { log: Vec<(char, u32, u32)> }
impl Mmio for Fake {
    fn read32(&mut self, o: u32) -> u32 { self.log.push(('r', o, 0)); o }
    fn write32(&mut self, o: u32, v: u32) {
        assert!(o == WINDOW_SELECT || (WINDOW..WINDOW + 0x10_0000).contains(&o), "bad write {o:#x}");
        self.log.push(('w', o, v));
    }
}

#[test]
fn read_moves_once_and_forget() {
    let (mut w, mut io) = (Window::new(), Fake::default());
    // 0x123454: base 0x100000 (mask 0xffffff00000) >> 16 = 0x10, offset 0x23454.
    assert_eq!(w.read32(&mut io, 0x123456 & !3), Ok(0x723454));
    w.read32(&mut io, 0x123450).unwrap();
    assert_eq!(io.log, vec![('w', 0x1700, 0x10), ('r', 0x723454, 0), ('r', 0x723450, 0)]);
    w.forget();
    io.log.clear();
    w.read32(&mut io, 0x123450).unwrap();
    assert_eq!(io.log[0], ('w', 0x1700, 0x10));
}

#[test]
fn write_crosses_part() {
    let (mut w, mut io) = (Window::new(), Fake::default());
    w.write(&mut io, 0xFFFF8, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
    assert_eq!(io.log, vec![('w', 0x1700, 0), ('w', 0x7FFFF8, 0x04030201), ('w', 0x7FFFFC, 0x08070605),
        ('w', 0x1700, 0x10), ('w', 0x700000, 0x0C0B0A09)]);
}

#[test]
fn errors_and_limit() {
    let (mut w, mut io) = (Window::new(), Fake::default());
    assert_eq!(w.write32(&mut io, 0x1000_0000_0000, 0), Err(Error::OutOfReach { address: 0x1000_0000_0000, len: 4 }));
    assert_eq!(w.read32(&mut io, 2), Err(Error::Unaligned { address: 2 }));
    assert_eq!(w.read(&mut io, 0, 6), Err(Error::BadLength { len: 6 }));
    assert!(io.log.is_empty());
    w.read32(&mut io, 0xFFF_FFFF_FFFC).unwrap();
    assert_eq!(io.log[0], ('w', 0x1700, 0x0FFF_FFF0));
    assert!(w.read(&mut io, u64::MAX & !3, 8).is_err());
}
