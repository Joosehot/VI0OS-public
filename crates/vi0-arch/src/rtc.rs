//! The real-time clock (the CMOS clock every PC has): its registers to a time.
//! The timer interrupt is for scheduling and can lose ticks; how long the machine
//! has been up is counted from this clock, which does not.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

/// The clock's registers, in the order `decode` takes them.
pub const REGISTERS: [u8; 6] = [0x00, 0x02, 0x04, 0x07, 0x08, 0x09];
/// Bit 7 set: the clock is changing its registers right now; read later.
pub const STATUS_A: u8 = 0x0A;
/// How the registers are written (see `decode`).
pub const STATUS_B: u8 = 0x0B;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Time {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

/// The registers `REGISTERS` (second, minute, hour, day, month, year) and status B.
/// Status B says whether they are binary (bit 2) or two decimal digits, and whether
/// the hour runs to 24 (bit 1) or to 12 with bit 7 of the hour for the afternoon.
/// None when they are not a time: the clock is not there, or it was read mid-change.
pub fn decode(raw: [u8; 6], status_b: u8) -> Option<Time> {
    let binary = status_b & 0x04 != 0;
    let number = |v: u8| -> Option<u8> {
        if binary {
            return Some(v);
        }
        (v >> 4 < 10 && v & 0xF < 10).then_some((v >> 4) * 10 + (v & 0xF))
    };
    let afternoon = status_b & 0x02 == 0 && raw[2] & 0x80 != 0;
    let mut hour = number(raw[2] & 0x7F)?;
    if status_b & 0x02 == 0 {
        // 12 at night is hour 0, 12 at noon is hour 12.
        hour = hour % 12 + if afternoon { 12 } else { 0 };
    }
    let t = Time {
        year: 2000 + number(raw[5])? as u16,
        month: number(raw[4])?,
        day: number(raw[3])?,
        hour,
        minute: number(raw[1])?,
        second: number(raw[0])?,
    };
    let fine = (1..=12).contains(&t.month) && (1..=31).contains(&t.day) && t.hour < 24 && t.minute < 60 && t.second < 60 && t.year < 2100;
    fine.then_some(t)
}

impl Time {
    /// Seconds since 1970-01-01 00:00:00 on the clock's own time (no zones, no leap seconds).
    pub fn seconds(&self) -> u64 {
        // Days from the calendar date: years start in March, so the leap day is the last one.
        let (y, m) = if self.month <= 2 { (self.year as u64 - 1, self.month as u64 + 9) } else { (self.year as u64, self.month as u64 - 3) };
        let days = 365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + self.day as u64 - 1;
        // The same count for 1970-01-01.
        const EPOCH: u64 = 719_468;
        (days - EPOCH) * 86_400 + self.hour as u64 * 3600 + self.minute as u64 * 60 + self.second as u64
    }
}

impl core::fmt::Display for Time {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(f, "{:04}-{:02}-{:02} {:02}:{:02}:{:02}", self.year, self.month, self.day, self.hour, self.minute, self.second)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_digits_and_binary() {
        let t = decode([0x07, 0x42, 0x19, 0x26, 0x11, 0x26], 0x02).unwrap();
        assert_eq!(t, Time { year: 2026, month: 11, day: 26, hour: 19, minute: 42, second: 7 });
        assert_eq!(t.to_string(), "2026-11-26 19:42:07");
        assert_eq!(decode([7, 42, 19, 26, 11, 26], 0x06), Some(t));
    }

    #[test]
    fn twelve_hour_clocks() {
        // The year 26, written the way status B says.
        let hour = |raw: u8, b: u8| decode([0, 0, raw, 1, 1, if b & 4 != 0 { 26 } else { 0x26 }], b).unwrap().hour;
        assert_eq!((hour(0x12, 0x00), hour(0x01, 0x00), hour(0x11, 0x00)), (0, 1, 11));
        assert_eq!((hour(0x92, 0x00), hour(0x81, 0x00), hour(0x91, 0x00)), (12, 13, 23));
        assert_eq!((hour(12, 0x04), hour(0x80 | 7, 0x04)), (0, 19));
    }

    #[test]
    fn what_is_not_a_time() {
        assert_eq!(decode([0xFF; 6], 0x02), None);
        assert!(decode([0, 0, 0, 1, 1, 0x26], 0x02).is_some());
        assert_eq!(decode([0x60, 0, 0, 1, 1, 0x26], 0x02), None);
        assert_eq!(decode([0, 0, 0, 0, 1, 0x26], 0x02), None);
        assert_eq!(decode([0, 0, 0x24, 1, 1, 0x26], 0x02), None);
        assert_eq!(decode([0, 0, 0, 1, 0x13, 0x26], 0x02), None);
        // A digit above 9 where two decimal digits are expected.
        assert_eq!(decode([0, 0, 0, 1, 1, 0x1A], 0x02), None);
    }

    #[test]
    fn seconds_since_1970() {
        let at = |year, month, day, hour, minute, second| Time { year, month, day, hour, minute, second }.seconds();
        assert_eq!(at(2000, 1, 1, 0, 0, 0), 946_684_800);
        assert_eq!(at(2026, 11, 26, 19, 42, 7), 1_795_722_127);
        // Across the end of February in a leap year and in an ordinary one.
        assert_eq!(at(2024, 3, 1, 0, 0, 0) - at(2024, 2, 28, 0, 0, 0), 2 * 86_400);
        assert_eq!(at(2026, 3, 1, 0, 0, 0) - at(2026, 2, 28, 0, 0, 0), 86_400);
        assert_eq!(at(2027, 1, 1, 0, 0, 5) - at(2026, 12, 31, 23, 59, 55), 10);
    }
}
