use std::collections::BTreeMap;
use vi0_arch::uart::*;

#[derive(Default)]
struct Mock {
    out: Vec<(u16, u8)>,
    inp: BTreeMap<u16, u8>,
}

impl PortIo for Mock {
    fn outb(&mut self, port: u16, value: u8) {
        // The scratch register (base + 7) keeps what is written to it: that is how a port is known to be there.
        if port & 7 == 7 {
            self.inp.insert(port, value);
            return;
        }
        self.out.push((port, value));
    }
    fn inb(&mut self, port: u16) -> u8 {
        *self.inp.get(&port).unwrap_or(&0)
    }
}

#[test]
fn init_sequences() {
    let mut u = Uart::new(Mock::default(), COM1);
    u.init(115200);
    assert_eq!(u.io().out, vec![(0x3F9, 0x00), (0x3FB, 0x80), (0x3F8, 0x01), (0x3F9, 0x00), (0x3FB, 0x03), (0x3FA, 0xC7), (0x3FC, 0x0B)]);
    let mut u = Uart::new(Mock::default(), COM1);
    u.init(9600);
    assert_eq!(&u.io().out[2..4], &[(0x3F8, 12), (0x3F9, 0)]);
    let mut u = Uart::new(Mock::default(), COM1);
    u.init(0);
    assert_eq!(&u.io().out[2..4], &[(0x3F8, 1), (0x3F9, 0)]);
}

/// A machine without the port answers every read with ones: nothing is set up, written or read.
#[test]
fn no_port() {
    struct Absent(Vec<(u16, u8)>);
    impl PortIo for Absent {
        fn outb(&mut self, port: u16, value: u8) {
            self.0.push((port, value));
        }
        fn inb(&mut self, _: u16) -> u8 {
            0xFF
        }
    }
    let mut u = Uart::new(Absent(Vec::new()), COM1);
    u.init(115200);
    assert!(!u.present());
    let probes = u.io().0.len();
    u.write_str("lost");
    assert_eq!((u.read_byte(), u.io().0.len()), (None, probes));
    assert!(u.io().0.iter().all(|w| w.0 == 0x3FF));
}

#[test]
fn write_and_read() {
    let mut m = Mock::default();
    m.inp.insert(0x3FD, 0x20);
    let mut u = Uart::new(m, COM1);
    u.write_str("a\nb");
    let sent: Vec<u8> = u.io().out.iter().filter(|w| w.0 == 0x3F8).map(|w| w.1).collect();
    assert_eq!(sent, vec![b'a', b'\r', b'\n', b'b']);
    let mut u = Uart::new(Mock::default(), COM1);
    assert_eq!(u.read_byte(), None);
    let mut m = Mock::default();
    m.inp.insert(0x3FD, 0x01);
    m.inp.insert(0x3F8, 0x41);
    let mut u = Uart::new(m, COM1);
    assert_eq!(u.read_byte(), Some(0x41));
}
