//! The shell's line editor: terminal bytes in, keys, an edited line out. It is
//! pure state and never touches a console, so the bare-metal console can drive
//! it the same way the hosted one does.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Key {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Tab,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    CtrlC,
    CtrlD,
    CtrlL,
    CtrlU,
    CtrlW,
    Esc,
}

/// Terminal bytes (UTF-8 and VT escape sequences) to keys.
#[derive(Default)]
pub struct Decoder {
    buf: Vec<u8>,
    /// The last byte was a carriage return: a line feed right after it is the same Enter.
    cr: bool,
}

impl Decoder {
    pub fn feed(&mut self, b: u8, out: &mut Vec<Key>) {
        if self.buf.is_empty() && b == b'\n' && core::mem::take(&mut self.cr) {
            return;
        }
        self.cr = false;
        self.buf.push(b);
        loop {
            let Some(&first) = self.buf.first() else { return };
            if first == 0x1b {
                if self.buf.len() == 1 {
                    return;
                }
                match self.buf[1] {
                    b'[' => {
                        let Some(end) = self.buf[2..].iter().position(|c| (0x40..=0x7e).contains(c)) else { return };
                        let seq: Vec<u8> = self.buf.drain(..end + 3).skip(2).collect();
                        out.push(match seq.as_slice() {
                            b"A" => Key::Up,
                            b"B" => Key::Down,
                            b"C" => Key::Right,
                            b"D" => Key::Left,
                            b"H" | b"1~" | b"7~" => Key::Home,
                            b"F" | b"4~" | b"8~" => Key::End,
                            b"3~" => Key::Delete,
                            _ => continue,
                        });
                    }
                    b'O' => {
                        if self.buf.len() < 3 {
                            return;
                        }
                        let c = self.buf[2];
                        self.buf.drain(..3);
                        out.push(match c {
                            b'A' => Key::Up,
                            b'B' => Key::Down,
                            b'C' => Key::Right,
                            b'D' => Key::Left,
                            b'H' => Key::Home,
                            b'F' => Key::End,
                            _ => continue,
                        });
                    }
                    _ => {
                        self.buf.remove(0);
                        out.push(Key::Esc);
                    }
                }
                continue;
            }
            let need = match first {
                0..=0x7f => 1,
                0xc0..=0xdf => 2,
                0xe0..=0xef => 3,
                0xf0..=0xf7 => 4,
                _ => {
                    self.buf.remove(0);
                    continue;
                }
            };
            if self.buf.len() < need {
                return;
            }
            let bytes: Vec<u8> = self.buf.drain(..need).collect();
            if need > 1 {
                if let Ok(s) = core::str::from_utf8(&bytes) {
                    out.extend(s.chars().map(Key::Char));
                }
                continue;
            }
            out.push(match first {
                b'\r' => {
                    self.cr = true;
                    Key::Enter
                }
                b'\n' => Key::Enter,
                0x7f | 0x08 => Key::Backspace,
                b'\t' => Key::Tab,
                1 => Key::Home,
                3 => Key::CtrlC,
                4 => Key::CtrlD,
                5 => Key::End,
                12 => Key::CtrlL,
                21 => Key::CtrlU,
                23 => Key::CtrlW,
                0x20..=0x7e => Key::Char(first as char),
                _ => continue,
            });
        }
    }
}

/// What a key did.
#[derive(Debug, PartialEq)]
pub enum Event {
    /// Nothing to show.
    None,
    /// The line or the cursor changed.
    Edit,
    /// Enter: the finished line.
    Line(String),
    /// Ctrl+C on an empty line.
    Cancel,
    /// Ctrl+D on an empty line.
    Eof,
    /// Ctrl+L.
    Clear,
    /// Tab with several ways to go on: show them.
    List(Vec<String>),
}

pub struct Editor {
    line: Vec<char>,
    cur: usize,
    history: Vec<String>,
    /// The history line shown; `history.len()` while a new line is being written.
    at: usize,
    /// The new line, kept while older ones are looked at.
    draft: Vec<char>,
}

impl Editor {
    pub fn new(history: Vec<String>) -> Editor {
        Editor { line: Vec::new(), cur: 0, at: history.len(), history, draft: Vec::new() }
    }

    pub fn text(&self) -> String {
        self.line.iter().collect()
    }

    /// Characters after the cursor.
    pub fn after(&self) -> usize {
        self.line.len() - self.cur
    }

    /// Adds a finished line to the history; false when it is the last line again (or empty).
    pub fn remember(&mut self, line: &str) -> bool {
        let new = !line.is_empty() && self.history.last().map(String::as_str) != Some(line);
        if new {
            self.history.push(line.to_string());
        }
        self.at = self.history.len();
        new
    }

    fn set(&mut self, text: Vec<char>) {
        self.cur = text.len();
        self.line = text;
    }

    /// One key. `complete` gets the text before the cursor and gives every way
    /// its last word could end (the whole word each time).
    pub fn key(&mut self, k: Key, complete: &dyn Fn(&str) -> Vec<String>) -> Event {
        match k {
            Key::Char(c) => {
                self.line.insert(self.cur, c);
                self.cur += 1;
            }
            Key::Enter => {
                let line: String = self.line.drain(..).collect();
                self.cur = 0;
                self.at = self.history.len();
                return Event::Line(line);
            }
            Key::Backspace if self.cur > 0 => {
                self.cur -= 1;
                self.line.remove(self.cur);
            }
            Key::Delete if self.cur < self.line.len() => {
                self.line.remove(self.cur);
            }
            Key::Left => self.cur = self.cur.saturating_sub(1),
            Key::Right => self.cur = (self.cur + 1).min(self.line.len()),
            Key::Home => self.cur = 0,
            Key::End => self.cur = self.line.len(),
            Key::Up if self.at > 0 => {
                if self.at == self.history.len() {
                    self.draft = self.line.clone();
                }
                self.at -= 1;
                self.set(self.history[self.at].chars().collect());
            }
            Key::Down if self.at < self.history.len() => {
                self.at += 1;
                let text = match self.history.get(self.at) {
                    Some(h) => h.chars().collect(),
                    None => core::mem::take(&mut self.draft),
                };
                self.set(text);
            }
            Key::CtrlU => {
                self.line.drain(..self.cur);
                self.cur = 0;
            }
            Key::CtrlW => {
                let mut start = self.cur;
                while start > 0 && self.line[start - 1].is_whitespace() {
                    start -= 1;
                }
                while start > 0 && !self.line[start - 1].is_whitespace() {
                    start -= 1;
                }
                self.line.drain(start..self.cur);
                self.cur = start;
            }
            Key::CtrlC if self.line.is_empty() => return Event::Cancel,
            Key::CtrlC => self.set(Vec::new()),
            Key::CtrlD if self.line.is_empty() => return Event::Eof,
            Key::CtrlD if self.cur < self.line.len() => {
                self.line.remove(self.cur);
            }
            Key::CtrlL => return Event::Clear,
            Key::Tab => return self.tab(complete),
            _ => return Event::None,
        }
        Event::Edit
    }

    fn tab(&mut self, complete: &dyn Fn(&str) -> Vec<String>) -> Event {
        let before: String = self.line[..self.cur].iter().collect();
        let found = complete(&before);
        let start = self.line[..self.cur].iter().rposition(|c| c.is_whitespace()).map_or(0, |i| i + 1);
        let typed = self.cur - start;
        let word = match found.as_slice() {
            [] => return Event::None,
            // A folder is gone on into; anything else is finished.
            [one] if one.ends_with('/') || one.ends_with('\\') => one.clone(),
            [one] => format!("{one} "),
            many => {
                let common = common_prefix(many);
                if common.chars().count() <= typed {
                    return Event::List(found);
                }
                common
            }
        };
        self.line.splice(start..self.cur, word.chars());
        self.cur = start + word.chars().count();
        Event::Edit
    }
}

fn common_prefix(words: &[String]) -> String {
    let first: Vec<char> = words[0].chars().collect();
    let mut n = first.len();
    for w in &words[1..] {
        n = n.min(first.iter().zip(w.chars()).take_while(|(a, b)| **a == *b).count());
    }
    first[..n].iter().collect()
}

/// Edit distance: how many letters must be added, dropped or changed to make `a` into `b`.
pub fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut last = row[0];
        row[0] = i;
        for j in 1..=b.len() {
            let here = row[j];
            row[j] = (last + (a[i - 1] != b[j - 1]) as usize).min(row[j] + 1).min(row[j - 1] + 1);
            last = here;
        }
    }
    row[b.len()]
}

/// For "did you mean": the words nearest to what was typed. A word that starts as
/// typed is nearest; otherwise the fewest edits away, two at most.
pub fn nearest<'a>(words: &[&'a str], typed: &str) -> Vec<&'a str> {
    let far = |w: &str| if w.starts_with(typed) { 0 } else { distance(w, typed) };
    let best = words.iter().map(|w| far(w)).min().unwrap_or(9).min(2);
    words.iter().copied().filter(|w| far(w) <= best).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_words() {
        let words = ["models", "load", "status", "add", "log", "shutdown"];
        assert_eq!((distance("modles", "models"), distance("stat", "status"), distance("chat", "chat")), (2, 2, 0));
        assert_eq!(nearest(&words, "lod"), ["load", "log"]);
        assert_eq!(nearest(&words, "s"), ["status", "shutdown"]);
        assert_eq!(nearest(&words, "modles"), ["models"]);
        assert!(nearest(&words, "zzzzzz").is_empty());
    }

    fn keys(bytes: &[u8]) -> Vec<Key> {
        let (mut d, mut out) = (Decoder::default(), Vec::new());
        for &b in bytes {
            d.feed(b, &mut out);
        }
        out
    }

    fn none(_: &str) -> Vec<String> {
        Vec::new()
    }

    /// Feeds the bytes to a new editor; the events that were not plain edits, and the editor.
    fn run(history: &[&str], bytes: &[u8], complete: &dyn Fn(&str) -> Vec<String>) -> (Vec<Event>, Editor) {
        let mut ed = Editor::new(history.iter().map(|s| s.to_string()).collect());
        let events = keys(bytes).into_iter().map(|k| ed.key(k, complete)).filter(|e| *e != Event::Edit).collect();
        (events, ed)
    }

    #[test]
    fn decodes_arrows_and_edit_keys() {
        assert_eq!(keys(b"\x1b[A\x1b[B\x1b[C\x1b[D"), [Key::Up, Key::Down, Key::Right, Key::Left]);
        assert_eq!(keys(b"\x1bOA\x1b[H\x1b[F\x1b[3~\x1b[1~"), [Key::Up, Key::Home, Key::End, Key::Delete, Key::Home]);
        assert_eq!(keys(b"\t\x7f\x08\x03\x04"), [Key::Tab, Key::Backspace, Key::Backspace, Key::CtrlC, Key::CtrlD]);
    }

    #[test]
    fn decodes_utf8_and_unknown_sequences() {
        assert_eq!(keys("hä€😀".as_bytes()), [Key::Char('h'), Key::Char('ä'), Key::Char('€'), Key::Char('😀')]);
        // An unknown sequence (F5) is dropped whole and what follows still arrives.
        assert_eq!(keys(b"\x1b[15~x"), [Key::Char('x')]);
    }

    #[test]
    fn crlf_is_one_enter() {
        assert_eq!(keys(b"a\r\nb\n\r"), [Key::Char('a'), Key::Enter, Key::Char('b'), Key::Enter, Key::Enter]);
        assert_eq!(keys(b"\n\n"), [Key::Enter, Key::Enter]);
    }

    #[test]
    fn edits_in_the_middle() {
        let (events, ed) = run(&[], b"helo\x1b[Dl\x1b[H\x1b[3~H\x1b[F!", &none);
        assert!(events.is_empty());
        assert_eq!(ed.text(), "Hello!");
        let (_, ed) = run(&[], b"load  qwen\x17", &none);
        assert_eq!(ed.text(), "load  ");
        let (_, ed) = run(&[], b"abc\x1b[D\x15", &none);
        assert_eq!((ed.text().as_str(), ed.after()), ("c", 1));
    }

    #[test]
    fn enter_gives_the_line_and_empties_the_editor() {
        let (events, ed) = run(&[], b"models\rhe", &none);
        assert_eq!(events, [Event::Line("models".into())]);
        assert_eq!(ed.text(), "he");
    }

    #[test]
    fn history_goes_up_and_back_to_the_draft() {
        let (_, ed) = run(&["models", "load a"], b"st\x1b[A", &none);
        assert_eq!(ed.text(), "load a");
        let (_, ed) = run(&["models", "load a"], b"st\x1b[A\x1b[A\x1b[A", &none);
        assert_eq!(ed.text(), "models");
        let (_, ed) = run(&["models", "load a"], b"st\x1b[A\x1b[A\x1b[B\x1b[B\x1b[B", &none);
        assert_eq!(ed.text(), "st");
        let mut ed = Editor::new(vec!["a".into()]);
        ed.remember("a");
        ed.remember("b");
        ed.remember("");
        assert_eq!(ed.history, ["a", "b"]);
    }

    #[test]
    fn tab_completes_one_extends_many_and_lists() {
        let words = |before: &str| -> Vec<String> {
            let word = before.rsplit(' ').next().unwrap_or("");
            ["llama3.1-8b", "llama3.2-1b", "qwen2.5-3b"].iter().filter(|w| w.starts_with(word)).map(|w| w.to_string()).collect()
        };
        let (_, ed) = run(&[], b"load q\t", &words);
        assert_eq!(ed.text(), "load qwen2.5-3b ");
        let (events, ed) = run(&[], b"load l\t", &words);
        assert_eq!((events.len(), ed.text().as_str()), (0, "load llama3."));
        let (events, ed) = run(&[], b"load l\t\t", &words);
        assert_eq!(events, [Event::List(vec!["llama3.1-8b".into(), "llama3.2-1b".into()])]);
        assert_eq!(ed.text(), "load llama3.");
        let (events, ed) = run(&[], b"load x\t", &words);
        assert_eq!((events, ed.text().as_str()), (vec![Event::None], "load x"));
        // In the middle of a line only the word before the cursor is replaced.
        let (_, ed) = run(&[], b"load q now\x1b[D\x1b[D\x1b[D\x1b[D\t", &words);
        assert_eq!(ed.text(), "load qwen2.5-3b  now");
    }

    #[test]
    fn a_folder_is_completed_without_a_space() {
        let (_, ed) = run(&[], b"add mo\t", &|_| vec!["models/".to_string()]);
        assert_eq!(ed.text(), "add models/");
    }

    #[test]
    fn ctrl_c_clears_a_line_and_cancels_an_empty_one() {
        let (events, ed) = run(&[], b"abc\x03", &none);
        assert_eq!((events.len(), ed.text().as_str()), (0, ""));
        let (events, _) = run(&[], b"\x03\x04", &none);
        assert_eq!(events, [Event::Cancel, Event::Eof]);
    }
}
