#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
pub trait PortIo {
    fn outb(&mut self, port: u16, value: u8);
    fn inb(&mut self, port: u16) -> u8;
}

pub const COM1: u16 = 0x3F8;

pub struct Uart<P: PortIo> {
    io: P,
    base: u16,
    /// False when `init` found no port at `base`: then nothing is written or read.
    present: bool,
}

impl<P: PortIo> Uart<P> {
    pub fn new(io: P, base: u16) -> Uart<P> {
        Uart { io, base, present: true }
    }

    fn port(&self, n: u16) -> u16 {
        self.base.wrapping_add(n)
    }

    /// Sets the port up, after checking that one is there: its scratch register must
    /// keep what is written to it. A machine without the port answers every read with
    /// ones, which would otherwise look like a byte waiting to be read, for ever.
    pub fn init(&mut self, baud: u32) {
        let scratch = self.port(7);
        self.present = [0x5A, 0xA5].into_iter().all(|v| {
            self.io.outb(scratch, v);
            self.io.inb(scratch) == v
        });
        if !self.present {
            return;
        }
        let b = if baud == 0 || baud > 115_200 { 115_200 } else { baud };
        let d = 115_200 / b;
        let writes = [
            (1, 0x00),
            (3, 0x80),
            (0, (d & 0xFF) as u8),
            (1, (d >> 8) as u8),
            (3, 0x03),
            (2, 0xC7),
            (4, 0x0B),
        ];
        for (off, v) in writes {
            let p = self.port(off);
            self.io.outb(p, v);
        }
    }

    pub fn present(&self) -> bool {
        self.present
    }

    pub fn write_byte(&mut self, b: u8) {
        if !self.present {
            return;
        }
        let lsr = self.port(5);
        for _ in 0..100_000 {
            if self.io.inb(lsr) & 0x20 != 0 {
                break;
            }
        }
        self.io.outb(self.base, b);
    }

    pub fn write_str(&mut self, s: &str) {
        for b in s.bytes() {
            if b == b'\n' {
                self.write_byte(b'\r');
            }
            self.write_byte(b);
        }
    }

    pub fn read_byte(&mut self) -> Option<u8> {
        let lsr = self.port(5);
        if self.present && self.io.inb(lsr) & 1 != 0 { Some(self.io.inb(self.base)) } else { None }
    }

    pub fn io(&self) -> &P {
        &self.io
    }
}
