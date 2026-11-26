//! PS/2 keyboard: scancodes (set 1, what the i8042 controller hands over when it
//! translates) in, the bytes a terminal would send out. A key is its character, an
//! arrow is its VT sequence, Ctrl+C is byte 3: so one line editor reads a keyboard
//! and a serial line the same way. US layout.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

/// The character of each make code 0x00..=0x39, and with Shift. 0 = no character.
const PLAIN: &[u8; 0x3A] = b"\0\x1b1234567890-=\x7f\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./\0*\0 ";
const SHIFT: &[u8; 0x3A] = b"\0\x1b!@#$%^&*()_+\x7f\tQWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 ";

const LEFT_SHIFT: u8 = 0x2A;
const RIGHT_SHIFT: u8 = 0x36;
const CTRL: u8 = 0x1D;
const CAPS_LOCK: u8 = 0x3A;
/// The prefix of the keys added after the first PC keyboard: the arrows, Home, End, Delete.
const EXTENDED: u8 = 0xE0;

#[derive(Default)]
pub struct Keyboard {
    shift: [bool; 2],
    ctrl: bool,
    caps: bool,
    extended: bool,
}

impl Keyboard {
    /// One byte from the keyboard; what it types is appended to `out`.
    pub fn feed(&mut self, code: u8, out: &mut Vec<u8>) {
        if code == EXTENDED {
            self.extended = true;
            return;
        }
        let extended = core::mem::take(&mut self.extended);
        let (pressed, key) = (code & 0x80 == 0, code & 0x7F);
        match (extended, key) {
            (false, LEFT_SHIFT) => self.shift[0] = pressed,
            (false, RIGHT_SHIFT) => self.shift[1] = pressed,
            (_, CTRL) => self.ctrl = pressed,
            (false, CAPS_LOCK) if pressed => self.caps = !self.caps,
            _ if !pressed => {}
            (true, key) => out.extend_from_slice(match key {
                0x48 => b"\x1b[A",
                0x50 => b"\x1b[B",
                0x4D => b"\x1b[C",
                0x4B => b"\x1b[D",
                0x47 => b"\x1b[H",
                0x4F => b"\x1b[F",
                0x53 => b"\x1b[3~",
                0x1C => b"\r",
                0x35 => b"/",
                _ => b"",
            }),
            (false, key) => {
                let Some(&c) = PLAIN.get(key as usize).filter(|c| **c != 0) else { return };
                let letter = c.is_ascii_lowercase();
                if self.ctrl && letter {
                    // Ctrl+A is 1 ... Ctrl+Z is 26.
                    out.push(c & 0x1F);
                } else if (self.shift[0] || self.shift[1]) != (self.caps && letter) {
                    out.push(SHIFT[key as usize]);
                } else {
                    out.push(c);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(codes: &[u8]) -> Vec<u8> {
        let (mut k, mut out) = (Keyboard::default(), Vec::new());
        for &c in codes {
            k.feed(c, &mut out);
        }
        out
    }

    #[test]
    fn letters_digits_and_releases() {
        // h e l p Enter, each pressed and released
        assert_eq!(typed(&[0x23, 0xA3, 0x12, 0x92, 0x26, 0xA6, 0x19, 0x99, 0x1C, 0x9C]), b"help\r");
        assert_eq!(typed(&[0x02, 0x0B, 0x39, 0x0C, 0x34]), b"10 -.");
        assert_eq!(typed(&[0x0E, 0x0F, 0x01]), b"\x7f\t\x1b");
    }

    #[test]
    fn shift_and_caps_lock() {
        // Shift+1, Shift+a, then released: a
        assert_eq!(typed(&[0x2A, 0x02, 0x1E, 0xAA, 0x1E]), b"!Aa");
        assert_eq!(typed(&[0x36, 0x28, 0xB6, 0x28]), b"\"'");
        // Caps Lock makes letters capital and leaves digits; Shift turns it back.
        assert_eq!(typed(&[0x3A, 0xBA, 0x1E, 0x02, 0x2A, 0x1E, 0x02]), b"A1a!");
    }

    #[test]
    fn control_keys() {
        // Ctrl+C, Ctrl+D, Ctrl+L, Ctrl+U; a digit with Ctrl stays itself
        assert_eq!(typed(&[0x1D, 0x2E, 0x20, 0x26, 0x16, 0x02, 0x9D, 0x2E]), [3, 4, 12, 21, b'1', b'c']);
        // The right Ctrl key is the extended one.
        assert_eq!(typed(&[0xE0, 0x1D, 0x2E, 0xE0, 0x9D, 0x2E]), [3, b'c']);
    }

    #[test]
    fn arrows_and_edit_keys() {
        assert_eq!(typed(&[0xE0, 0x48, 0xE0, 0xC8, 0xE0, 0x50, 0xE0, 0x4D, 0xE0, 0x4B]), b"\x1b[A\x1b[B\x1b[C\x1b[D");
        assert_eq!(typed(&[0xE0, 0x47, 0xE0, 0x4F, 0xE0, 0x53, 0xE0, 0x1C]), b"\x1b[H\x1b[F\x1b[3~\r");
        // The fake Shift some keyboards wrap around extended keys types nothing and holds nothing down.
        assert_eq!(typed(&[0xE0, 0x2A, 0xE0, 0x48, 0xE0, 0xC8, 0xE0, 0xAA, 0x1E]), b"\x1b[Aa");
    }

    #[test]
    fn unknown_codes_type_nothing() {
        assert_eq!(typed(&[0x00, 0x3B, 0x57, 0x7F, 0xFA, 0xE0, 0x5B]), b"");
    }
}
