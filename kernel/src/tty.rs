//! The console of the bare-metal build: text goes to the framebuffer and to the
//! serial port, and the line being edited is drawn again in place on both. On the
//! serial side that is done with the VT sequences any terminal understands, so VO
//! can be used over a serial line with the same line editing as on the screen.
use crate::Ports;
use alloc::format;
use vi0_arch::fbcon::Console;
use vi0_arch::uart::Uart;

pub struct Tty {
    pub serial: Uart<Ports>,
    screen: Option<Console<'static>>,
    /// Where the line being edited starts: its row, and how far the screen had scrolled then.
    anchor: (usize, usize),
    /// The rows that line took when it was last drawn.
    rows: usize,
}

impl Tty {
    pub fn new(serial: Uart<Ports>, screen: Option<Console<'static>>) -> Tty {
        Tty { serial, screen, anchor: (0, 0), rows: 1 }
    }

    pub fn out(&mut self, text: &str) {
        self.serial.write_str(text);
        if let Some(s) = &mut self.screen {
            s.write_str(text);
        }
    }

    pub fn clear(&mut self) {
        self.serial.write_str("\x1b[2J\x1b[H");
        if let Some(s) = &mut self.screen {
            s.clear();
        }
    }

    pub fn set_colors(&mut self, fg: u32, bg: u32) {
        if let Some(s) = &mut self.screen {
            s.set_colors(fg, bg);
        }
    }

    /// A line to edit starts where the cursor is (on a line of its own).
    pub fn start_line(&mut self) {
        if self.screen.as_ref().is_some_and(|s| s.cursor().0 != 0) {
            self.out("\n");
        }
        if let Some(s) = &self.screen {
            self.anchor = (s.cursor().1, s.scrolled());
        }
        self.rows = 1;
    }

    /// Draws the line being edited again: the prompt, the text, and the cursor
    /// `after` characters before the end of the text (`cursor`: show it).
    pub fn line(&mut self, prompt: &str, text: &str, after: usize, cursor: bool) {
        let mut vt = format!("\r\x1b[K{prompt}{text}");
        if after > 0 {
            vt += &format!("\x1b[{after}D");
        }
        self.serial.write_str(&vt);

        let Some(s) = &mut self.screen else { return };
        let columns = s.columns().max(1);
        // The row the line starts on now: writing at the bottom scrolls it up.
        let start = |s: &Console, anchor: (usize, usize)| anchor.0.saturating_sub(s.scrolled() - anchor.1);
        s.set_cursor(0, start(s, self.anchor));
        s.write_str(prompt);
        s.write_str(text);
        let row = start(s, self.anchor);
        let (end_col, end_row) = s.cursor();
        // What is left of a longer line drawn before: the rest of this row and the rows it had below.
        s.clear_line_end();
        for below in end_row + 1..row + self.rows {
            s.set_cursor(0, below);
            s.clear_line_end();
        }
        self.rows = end_row + 1 - row.min(end_row);
        if cursor {
            let at = prompt.chars().count() + text.chars().count() - after.min(text.chars().count());
            s.mark(at % columns, row + at / columns);
        }
        s.set_cursor(end_col, end_row);
    }
}

impl core::fmt::Write for Tty {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.out(s);
        Ok(())
    }
}
