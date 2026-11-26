//! The VO shell: what a person sees when VO starts. A text console with the
//! banner, a prompt with history and Tab completion (src/line.rs), and the
//! commands to add, load, talk to and watch models. It talks to the scheduler
//! directly and sends chat requests through VO's own HTTP API, the same door
//! other programs use, so the shell and the API can never disagree.
//!
//! Nothing here may take VO down: every failure ends as one line on the screen.
use crate::config::{Config, ModelConfig};
use crate::line::{Decoder, Editor, Event, Key};
use crate::metrics::{Metrics, Report};
use crate::scheduler::{Handle, ModelState, State};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

const GB: f64 = (1u64 << 30) as f64;
const PROMPT: &str = "vo> ";

/// name, arguments, what it does
const COMMANDS: &[(&str, &str, &str)] = &[
    ("models", "", "the models on disk, in RAM and in VRAM"),
    ("load", "<model>", "bring a model into VRAM"),
    ("unload", "<model>", "take a model out of VRAM"),
    ("chat", "<model>", "talk with a model"),
    ("ask", "<model> \"<prompt>\"", "one answer"),
    ("status", "", "VRAM, RAM, queue and tokens a second, live"),
    ("add", "<path or url> [name]", "bring a GGUF model into VO's model store"),
    ("log", "", "what the scheduler decided lately, and why"),
    ("help", "", "this list"),
    ("clear", "", "an empty screen"),
    ("shutdown", "", "stop VO"),
];
const TAKES_MODEL: &[&str] = &["load", "unload", "chat", "ask"];

pub struct Shell {
    pub sched: Handle,
    pub metrics: Arc<Metrics>,
    pub names: Arc<RwLock<Vec<String>>>,
    pub http: reqwest::Client,
    pub listen: String,
    /// The configuration file; the model store is `models/` next to it.
    pub config: PathBuf,
    pub logs: PathBuf,
}

/// Raw console mode: keys arrive one by one, with VT sequences for the arrows.
#[cfg(windows)]
mod console {
    use windows_sys::Win32::System::Console::*;

    /// Puts the console back as it was when dropped.
    pub struct Raw {
        input: isize,
        old_in: u32,
        output: isize,
        old_out: u32,
    }

    /// None when the input or the output is not a console (a pipe, a file).
    pub fn raw() -> Option<Raw> {
        unsafe {
            let (i, o) = (GetStdHandle(STD_INPUT_HANDLE), GetStdHandle(STD_OUTPUT_HANDLE));
            let (mut old_in, mut old_out) = (0, 0);
            if GetConsoleMode(i, &mut old_in) == 0 || GetConsoleMode(o, &mut old_out) == 0 {
                return None;
            }
            // No line editing, echo or Ctrl+C handling by the console: they are ours.
            if SetConsoleMode(i, ENABLE_VIRTUAL_TERMINAL_INPUT) == 0 {
                return None;
            }
            SetConsoleMode(o, old_out | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            Some(Raw { input: i as isize, old_in, output: o as isize, old_out })
        }
    }

    impl Drop for Raw {
        fn drop(&mut self) {
            unsafe {
                SetConsoleMode(self.input as _, self.old_in);
                SetConsoleMode(self.output as _, self.old_out);
            }
        }
    }
}

#[cfg(not(windows))]
mod console {
    pub struct Raw;
    /// Not written for this host yet: the terminal's own line editing is used.
    pub fn raw() -> Option<Raw> {
        None
    }
}

enum Input {
    Line(String),
    /// Ctrl+C on an empty line.
    Cancel,
    /// The input ended (Ctrl+D, or the end of a piped script).
    Eof,
}

/// The console: keys in (from a thread that reads stdin), text out.
struct Term {
    keys: mpsc::UnboundedReceiver<u8>,
    eof: bool,
    dec: Decoder,
    pending: VecDeque<Key>,
    ed: Editor,
    /// We draw the line being edited (raw console).
    raw: bool,
    /// Nobody shows what is typed (a pipe): finished lines are printed, so a transcript reads well.
    echo: bool,
    color: bool,
    history: PathBuf,
    _raw: Option<console::Raw>,
}

impl Term {
    fn open(logs: &Path) -> Term {
        let raw = console::raw();
        let (tx, keys) = mpsc::unbounded_channel();
        std::thread::spawn(move || {
            let mut buf = [0u8; 256];
            loop {
                match std::io::stdin().read(&mut buf) {
                    Ok(0) | Err(_) => return,
                    Ok(n) => {
                        if buf[..n].iter().any(|b| tx.send(*b).is_err()) {
                            return;
                        }
                    }
                }
            }
        });
        let history = logs.join("history.txt");
        let old: Vec<String> = std::fs::read_to_string(&history).unwrap_or_default().lines().map(String::from).collect();
        let old = old[old.len().saturating_sub(500)..].to_vec();
        Term {
            keys,
            eof: false,
            dec: Decoder::default(),
            pending: VecDeque::new(),
            ed: Editor::new(old),
            raw: raw.is_some(),
            echo: !std::io::stdin().is_terminal(),
            color: std::io::stdout().is_terminal(),
            history,
            _raw: raw,
        }
    }

    fn out(&self, text: &str) {
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(text.as_bytes());
        let _ = o.flush();
    }

    fn say(&self, text: &str) {
        self.out(&format!("{text}\n"));
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }

    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }

    /// One line that says what went wrong.
    fn fail(&self, text: &str) {
        self.say(&format!("{} {text}", self.paint("31", "!")));
    }

    /// The next key; None when the input has ended.
    async fn key(&mut self) -> Option<Key> {
        loop {
            if let Some(k) = self.pending.pop_front() {
                return Some(k);
            }
            if self.eof {
                return None;
            }
            match self.keys.recv().await {
                Some(b) => {
                    let mut out = Vec::new();
                    self.dec.feed(b, &mut out);
                    self.pending.extend(out);
                }
                None => self.eof = true,
            }
        }
    }

    /// Returns when Ctrl+C is pressed. Everything else typed meanwhile is kept
    /// for the next line, and the end of the input is not an interruption.
    async fn interrupt(&mut self) {
        loop {
            if self.eof {
                std::future::pending::<()>().await;
            }
            match self.keys.recv().await {
                Some(b) => {
                    let mut out = Vec::new();
                    self.dec.feed(b, &mut out);
                    for k in out {
                        if k == Key::CtrlC {
                            return;
                        }
                        self.pending.push_back(k);
                    }
                }
                None => self.eof = true,
            }
        }
    }

    fn draw(&self, prompt: &str) {
        if !self.raw {
            return;
        }
        let mut line = format!("\r\x1b[K{prompt}{}", self.ed.text());
        if self.ed.after() > 0 {
            line += &format!("\x1b[{}D", self.ed.after());
        }
        self.out(&line);
    }

    async fn read_line(&mut self, prompt: &str, complete: &dyn Fn(&str) -> Vec<String>) -> Input {
        if self.raw {
            self.draw(prompt);
        } else if !self.echo {
            self.out(prompt);
        }
        loop {
            let Some(k) = self.key().await else {
                if self.raw {
                    self.out("\r\n");
                }
                return Input::Eof;
            };
            match self.ed.key(k, complete) {
                Event::None => {}
                Event::Edit => self.draw(prompt),
                Event::Line(line) => {
                    if self.raw {
                        self.out("\r\n");
                    } else if self.echo {
                        self.say(&format!("{prompt}{line}"));
                    }
                    return Input::Line(line);
                }
                Event::Cancel => {
                    if self.raw {
                        self.out("^C\r\n");
                    }
                    return Input::Cancel;
                }
                Event::Eof => {
                    if self.raw {
                        self.out("\r\n");
                    }
                    return Input::Eof;
                }
                Event::Clear => {
                    self.out("\x1b[2J\x1b[H");
                    self.draw(prompt);
                }
                Event::List(found) => {
                    if self.raw {
                        self.out(&format!("\r\n{}\r\n", found.join("   ")));
                        self.draw(prompt);
                    }
                }
            }
        }
    }

    /// Adds a line to the history, here and in the file the next start reads.
    fn remember(&mut self, line: &str) {
        if !self.ed.remember(line) {
            return;
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&self.history) {
            let _ = writeln!(f, "{line}");
        }
    }
}

/// How an answer ended.
enum Reply {
    Done { tokens: u64, first_s: f64, total_s: f64, finish: String },
    Stopped,
    Failed(String),
}

impl Shell {
    fn names(&self) -> Vec<String> {
        self.names.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn store(&self) -> PathBuf {
        self.config.parent().unwrap_or(Path::new("")).join("models")
    }

    pub async fn run(&self) {
        let mut term = Term::open(&self.logs);
        if term.raw {
            term.out("\x1b]0;VI0OS\x07");
        }
        term.say(&format!("\n{}\n", vi0_arch::fbcon::BANNER));
        let gpu = match self.sched.snapshot().await {
            Some(s) => match s.vram {
                Some(v) => format!("{}, {:.1} GB VRAM", s.gpu, v.total as f64 / GB),
                None => s.gpu,
            },
            None => "no GPU found".into(),
        };
        term.say(&format!("{gpu} · API for other programs: http://{}/v1", self.listen));
        let n = self.names().len();
        term.say(&match n {
            0 => "No models yet. Add one:  add <path or url of a .gguf file>".to_string(),
            1 => format!("1 model. Type {} for the commands, or: chat {}", term.bold("help"), self.names()[0]),
            n => format!("{n} models. Type {} for the commands, {} to see them.", term.bold("help"), term.bold("models")),
        });
        term.say("");
        loop {
            let names = self.names();
            let complete = move |before: &str| complete(before, &names);
            match term.read_line(PROMPT, &complete).await {
                Input::Eof => break,
                Input::Cancel => term.say("(shutdown stops VO)"),
                Input::Line(line) => {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    if !self.command(&mut term, line).await {
                        break;
                    }
                    // After the command, so that `shutdown` is never the line the up arrow offers first.
                    term.remember(line);
                }
            }
        }
        term.say("VO is shutting down: the models leave VRAM.");
    }

    /// Runs one command line; false when it was `shutdown`.
    async fn command(&self, term: &mut Term, line: &str) -> bool {
        let (cmd, rest) = split(line);
        match cmd {
            "help" | "?" => self.help(term),
            "models" | "ls" => self.models(term).await,
            "status" => self.status(term).await,
            "log" => self.log(term),
            "load" | "unload" | "chat" => {
                if let Some((i, name)) = self.model_arg(term, cmd, rest) {
                    match cmd {
                        "load" => self.load(term, i, &name).await,
                        "unload" => self.unload(term, i, &name).await,
                        _ => self.chat(term, &name).await,
                    }
                }
            }
            "ask" => self.ask(term, rest).await,
            "add" => self.add(term, rest).await,
            "clear" | "cls" => term.out("\x1b[2J\x1b[H"),
            "shutdown" | "exit" | "quit" => return false,
            _ => {
                // The nearest commands only: what starts as typed, or else the fewest edits away (two at most).
                let far = |c: &str| if c.starts_with(cmd) { 0 } else { distance(c, cmd) };
                let nearest = COMMANDS.iter().map(|c| far(c.0)).min().unwrap_or(9).min(2);
                let near: Vec<&str> = COMMANDS.iter().map(|c| c.0).filter(|c| far(c) <= nearest).collect();
                match near.as_slice() {
                    [] => term.fail(&format!("There is no command {cmd:?}. help lists the commands.")),
                    near => term.fail(&format!("There is no command {cmd:?}. Did you mean {}? help lists them all.", near.join(" or "))),
                }
            }
        }
        true
    }

    fn help(&self, term: &Term) {
        term.say("Commands:");
        for (name, args, what) in COMMANDS {
            term.say(&format!("  {:<30} {what}", format!("{name} {args}")));
        }
        term.say("\nTab completes commands, model names and file paths. The up and down arrows bring back earlier lines.");
        term.say("In a chat: /exit leaves, /clear forgets the conversation, Ctrl+C stops an answer.");
        term.say(&format!("Other programs reach the same models at http://{}/v1 (OpenAI-compatible).", self.listen));
    }

    /// The model a command names, by its name or the start of it; says what is wrong otherwise.
    fn model_arg(&self, term: &Term, cmd: &str, rest: &str) -> Option<(usize, String)> {
        let names = self.names();
        let (word, _) = split(rest);
        let known = || match names.is_empty() {
            true => "There are no models yet: add <path or url of a .gguf file>".to_string(),
            false => format!("The models are: {}", names.join(", ")),
        };
        if word.is_empty() {
            let args = COMMANDS.iter().find(|c| c.0 == cmd).map_or("<model>", |c| c.1);
            term.fail(&format!("Which model? Usage: {cmd} {args}\n  {}", known()));
            return None;
        }
        let starts: Vec<&String> = names.iter().filter(|n| n.starts_with(word)).collect();
        let found = match (names.iter().position(|n| n == word), starts.as_slice()) {
            (Some(i), _) => Some(i),
            (None, [one]) => names.iter().position(|n| n == *one),
            _ => None,
        };
        if let Some(i) = found {
            return Some((i, names[i].clone()));
        }
        match starts.as_slice() {
            [] => term.fail(&format!("There is no model {word:?}. {}", known())),
            many => {
                let which: Vec<&str> = many.iter().map(|n| n.as_str()).collect();
                term.fail(&format!("{word:?} could be {}. Type a little more of the name.", which.join(" or ")));
            }
        }
        None
    }

    async fn models(&self, term: &Term) {
        match self.sched.snapshot().await {
            Some(s) if s.models.is_empty() => term.say("No models yet. Add one:  add <path or url of a .gguf file>"),
            Some(s) => term.out(&table(&s, None)),
            None => term.fail("The scheduler does not answer."),
        }
    }

    async fn status(&self, term: &mut Term) {
        loop {
            let Some(s) = self.sched.snapshot().await else { return term.fail("The scheduler does not answer.") };
            let r = self.metrics.report();
            let (used, total) = s.vram.map_or((0.0, 0.0), |v| (v.used as f64 / GB, v.total as f64 / GB));
            let bar = |part: f64, whole: f64| {
                let n = if whole > 0.0 { ((part / whole * 20.0).round() as usize).min(20) } else { 0 };
                format!("[{}{}]", "█".repeat(n), "░".repeat(20 - n))
            };
            let answering: u32 = s.models.iter().map(|m| m.inflight).sum();
            let mut text = format!(
                "{} · {} · up {} · API http://{}/v1\n\n",
                term.bold("VI0OS"),
                s.gpu,
                span(r.uptime_s),
                self.listen
            );
            text += &format!("VRAM      {} {used:5.1} / {total:.1} GB   (VO may use {:.1} GB)\n", bar(used, total), s.vram_budget as f64 / GB);
            let (pinned, budget) = (s.ram_pinned as f64 / GB, s.ram_budget as f64 / GB);
            text += &format!("RAM tier  {} {pinned:5.1} / {budget:.1} GB   (models kept ready in RAM)\n", bar(pinned, budget));
            text += &format!(
                "requests  {} waiting · {answering} being answered · {:.0} tokens/s now\n\n",
                s.queued,
                self.metrics.tokens_per_s()
            );
            text += &table(&s, Some(&r));
            if !term.raw {
                return term.out(&text);
            }
            term.out(&format!("\x1b[H\x1b[J{text}\n{}\n", term.dim("Live. Any key returns to the prompt.")));
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                _ = term.key() => return,
            }
        }
    }

    fn log(&self, term: &Term) {
        let events = self.metrics.report().events;
        if events.is_empty() {
            term.say("Nothing has been decided yet.");
        }
        for e in events {
            term.say(&e);
        }
        term.say(&term.dim(&format!("The whole log: {}", self.logs.join("vi0os.log").display())));
    }

    async fn load(&self, term: &mut Term, i: usize, name: &str) {
        let state = |s: Option<State>| s.and_then(|s| s.models.into_iter().nth(i));
        if state(self.sched.snapshot().await).is_some_and(|m| matches!(m.state, "ready" | "running")) {
            return term.say(&format!("{name} is already in VRAM."));
        }
        self.sched.retry(i);
        term.say(&format!("Loading {name} into VRAM ..."));
        let t = Instant::now();
        let lease = tokio::select! {
            l = self.sched.submit(i, 2, "vo-shell".into()) => l,
            _ = term.interrupt() => return term.say("(Not waiting any longer. A load that has started still finishes.)"),
        };
        match lease {
            Ok(lease) => {
                drop(lease);
                let vram = state(self.sched.snapshot().await).map_or(0.0, |m| m.footprint as f64 / GB);
                term.say(&format!("{name} is in VRAM ({vram:.2} GB), ready after {:.2} s.", t.elapsed().as_secs_f64()));
            }
            Err(r) => self.model_failed(term, name, &r.message),
        }
    }

    fn model_failed(&self, term: &Term, name: &str, message: &str) {
        term.fail(message);
        if message.contains("not found") {
            term.say(&format!("  Put the file back and type: load {name}. Or add the model again under another name."));
        }
        let log = self.logs.join(format!("{name}.log"));
        if log.exists() {
            term.say(&term.dim(&format!("  The model's own log: {}", log.display())));
        }
    }

    async fn unload(&self, term: &mut Term, i: usize, name: &str) {
        match self.sched.unload(i).await {
            Err(e) => term.fail(&format!("{e}. (models shows where every model is.)")),
            Ok(message) => {
                // Out of VRAM takes about 50 ms; a model that is answering leaves later.
                let t = Instant::now();
                while t.elapsed() < Duration::from_secs(2) {
                    let off = self.sched.snapshot().await.and_then(|s| s.models.into_iter().nth(i)).is_some_and(|m| m.state == "off");
                    if off {
                        return term.say(&format!("{name} is out of VRAM."));
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                term.say(&format!("{message}."));
            }
        }
    }

    /// Sends the conversation through VO's API and prints the answer as it comes.
    /// `text` gets what was printed, also when the answer was stopped or failed.
    async fn answer(&self, term: &mut Term, model: &str, messages: &[Value], text: &mut String) -> Reply {
        let body = json!({ "model": model, "messages": messages, "stream": true, "max_tokens": 1024, "user": "vo-shell" });
        let t = Instant::now();
        let request = self.http.post(format!("http://{}/v1/chat/completions", self.listen)).header("x-vi0os-priority", "high").json(&body).send();
        let response = tokio::select! {
            r = request => r,
            _ = term.interrupt() => return Reply::Stopped,
        };
        let response = match response {
            Ok(r) => r,
            Err(e) => return Reply::Failed(format!("VO's API did not answer: {e}")),
        };
        if !response.status().is_success() {
            let v: Value = response.json().await.unwrap_or_default();
            return Reply::Failed(v["error"]["message"].as_str().unwrap_or("The request was refused.").to_string());
        }
        let mut stream = response.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        let (mut first, mut tokens, mut finish) = (None, 0, String::new());
        loop {
            let chunk = tokio::select! {
                c = stream.next() => c,
                _ = term.interrupt() => return Reply::Stopped,
            };
            let chunk = match chunk {
                Some(Ok(c)) => c,
                Some(Err(_)) => return Reply::Failed("The answer was cut off: the model's process stopped. VO starts it again when it is asked next.".into()),
                None => break,
            };
            buf.extend_from_slice(&chunk);
            while let Some(end) = buf.windows(2).position(|w| w == b"\n\n") {
                let event: Vec<u8> = buf.drain(..end + 2).collect();
                let event = String::from_utf8_lossy(&event);
                let Some(data) = event.trim().strip_prefix("data:") else { continue };
                let Ok(v) = serde_json::from_str::<Value>(data.trim()) else { continue };
                if let Some(e) = v["error"]["message"].as_str() {
                    return Reply::Failed(e.to_string());
                }
                if let Some(piece) = v["choices"][0]["delta"]["content"].as_str().filter(|p| !p.is_empty()) {
                    first.get_or_insert(t.elapsed().as_secs_f64());
                    term.out(piece);
                    text.push_str(piece);
                }
                if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
                    finish = f.to_string();
                }
                if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
                    tokens = n;
                }
            }
        }
        if finish.is_empty() {
            return Reply::Failed("The answer was cut off: the model's process stopped. VO starts it again when it is asked next.".into());
        }
        let total_s = t.elapsed().as_secs_f64();
        Reply::Done { tokens, first_s: first.unwrap_or(total_s), total_s, finish }
    }

    /// Prints how an answer ended (`printed`: some of it is on the screen). True when the answer is whole.
    fn after_answer(&self, term: &Term, model: &str, reply: Reply, printed: bool) -> bool {
        if printed {
            term.out("\n");
        }
        match reply {
            Reply::Done { tokens, first_s, total_s, finish } => {
                let rate = tokens.saturating_sub(1) as f64 / (total_s - first_s).max(1e-3);
                let cut = if finish == "length" { " · stopped at the length limit" } else { "" };
                if !printed {
                    term.say(&term.dim("(The model answered with nothing.)"));
                }
                term.say(&term.dim(&format!("({tokens} tokens · first after {first_s:.2} s · {rate:.0} tokens/s{cut})")));
                true
            }
            Reply::Stopped => {
                term.say(&term.dim("(stopped)"));
                false
            }
            Reply::Failed(e) => {
                self.model_failed(term, model, &e);
                if e.contains("does not fit the context") {
                    term.say("  The conversation is longer than the model can read at once. /clear starts a new one.");
                }
                false
            }
        }
    }

    async fn ask(&self, term: &mut Term, rest: &str) {
        let Some((_, name)) = self.model_arg(term, "ask", rest) else { return };
        let prompt = split(rest).1.trim();
        let prompt = prompt.strip_prefix('"').and_then(|p| p.strip_suffix('"')).unwrap_or(prompt);
        if prompt.is_empty() {
            return term.fail(&format!("Ask what? Usage: ask {name} \"<prompt>\""));
        }
        let mut text = String::new();
        let reply = self.answer(term, &name, &[json!({ "role": "user", "content": prompt })], &mut text).await;
        self.after_answer(term, &name, reply, !text.is_empty());
    }

    async fn chat(&self, term: &mut Term, model: &str) {
        term.say(&term.dim(&format!("Chatting with {model}. /exit leaves, /clear forgets the conversation, Ctrl+C stops an answer.")));
        let mut messages: Vec<Value> = Vec::new();
        // A chat has its own history: what was said to a model is no command to bring back at the prompt.
        let commands = std::mem::replace(&mut term.ed, Editor::new(Vec::new()));
        loop {
            let line = match term.read_line("you> ", &|_: &str| Vec::new()).await {
                Input::Line(l) => l,
                Input::Cancel | Input::Eof => break,
            };
            let line = line.trim();
            match line {
                "" => continue,
                "/exit" | "/quit" | "/bye" => break,
                "/clear" => {
                    messages.clear();
                    term.say(&term.dim("(The conversation is forgotten.)"));
                    continue;
                }
                l if l.starts_with('/') => {
                    term.say("In a chat: /exit leaves, /clear forgets the conversation. Anything else goes to the model.");
                    continue;
                }
                _ => {}
            }
            term.ed.remember(line);
            messages.push(json!({ "role": "user", "content": line }));
            term.out(&format!("{} ", term.bold(&format!("{model}>"))));
            let mut text = String::new();
            let reply = self.answer(term, model, &messages, &mut text).await;
            match (self.after_answer(term, model, reply, !text.is_empty()), text.is_empty()) {
                // A stopped answer stays in the conversation as far as it got.
                (_, false) => messages.push(json!({ "role": "assistant", "content": text })),
                (_, true) => {
                    messages.pop();
                }
            }
        }
        term.ed = commands;
        term.say(&term.dim(&format!("(Left the chat. {model} stays in VRAM until VO needs the room.)")));
    }

    async fn add(&self, term: &mut Term, rest: &str) {
        let args = words(rest);
        let Some(src) = args.first() else {
            return term.fail("Add what? Usage: add <path or url of a .gguf file> [name]");
        };
        let url = src.starts_with("http://") || src.starts_with("https://");
        let file = match url {
            true => src.split(['?', '#']).next().unwrap_or("").rsplit('/').next().unwrap_or("").to_string(),
            false => Path::new(src).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default(),
        };
        if !file.to_lowercase().ends_with(".gguf") {
            return term.fail(&format!("VO takes model files in the GGUF format, whose names end in .gguf. {src:?} does not."));
        }
        let name = args.get(1).cloned().unwrap_or_else(|| default_name(&file));
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
            return term.fail(&format!("A model's name is made of letters, digits, '.', '-' and '_'. {name:?} is not."));
        }
        if self.names().contains(&name) {
            return term.fail(&format!("There is already a model called {name}. To add this file under another name: add {src} <name>"));
        }
        let store = self.store();
        if let Err(e) = std::fs::create_dir_all(&store) {
            return term.fail(&format!("The model store {} cannot be made: {e}", store.display()));
        }
        let dest = store.join(&file);
        let part = store.join(format!("{file}.part"));
        // The file comes into the store as `part` and takes its name only when it is whole and readable.
        let arrived = if url {
            match self.download(term, src, &part).await {
                Ok(()) => true,
                Err(e) => {
                    let _ = std::fs::remove_file(&part);
                    return term.fail(&e);
                }
            }
        } else {
            let from = PathBuf::from(src);
            let Ok(meta) = std::fs::metadata(&from) else {
                return term.fail(&format!("There is no file at {src}."));
            };
            if let Err(e) = crate::engine::probe(&from) {
                return term.fail(&format!("VO cannot run this file: {e}."));
            }
            let same = |a: &Path, b: &Path| a.canonicalize().ok().zip(b.canonicalize().ok()).is_some_and(|(a, b)| a == b);
            if same(&from, &dest) {
                false
            } else if let Ok(there) = std::fs::metadata(&dest) {
                if there.len() != meta.len() {
                    return term.fail(&format!("{} is already in the store and is a different file. Rename one of them.", dest.display()));
                }
                false
            } else {
                term.say(&format!("Copying {:.2} GB into the model store ...", meta.len() as f64 / GB));
                let to = part.clone();
                match tokio::task::spawn_blocking(move || std::fs::copy(from, to)).await {
                    Ok(Ok(_)) => true,
                    Ok(Err(e)) => {
                        let _ = std::fs::remove_file(&part);
                        return term.fail(&format!("The copy failed: {e}"));
                    }
                    Err(e) => return term.fail(&format!("The copy failed: {e}")),
                }
            }
        };
        let checked = if arrived { &part } else { &dest };
        let about = match crate::engine::probe(checked) {
            Ok(a) => a,
            Err(e) => {
                if arrived {
                    let _ = std::fs::remove_file(&part);
                }
                return term.fail(&format!("VO cannot run this file: {e}."));
            }
        };
        if arrived {
            if let Err(e) = std::fs::rename(&part, &dest) {
                return term.fail(&format!("{} could not be put in place: {e}", dest.display()));
            }
        }
        if let Err(e) = Config::append_model(&self.config, &name, &format!("models/{file}")) {
            return term.fail(&format!("The model is in the store, but the configuration could not be written: {e}"));
        }
        // The scheduler and the metrics know the model before the API can name it.
        self.metrics.add_model();
        if self.sched.add(ModelConfig::new(name.clone(), dest.clone())).await.is_none() {
            return term.fail("The scheduler does not answer. The model is in the store and is there at the next start.");
        }
        self.names.write().unwrap_or_else(|p| p.into_inner()).push(name.clone());
        let gb = std::fs::metadata(&dest).map_or(0.0, |m| m.len() as f64 / GB);
        term.say(&format!("Added {} ({about}, {gb:.2} GB). Try:  chat {name}", term.bold(&name)));
    }

    /// Downloads `url` into `to`, showing how far it is. Ctrl+C stops it.
    async fn download(&self, term: &mut Term, url: &str, to: &Path) -> Result<(), String> {
        let stopped = || "The download was stopped.".to_string();
        let response = tokio::select! {
            r = self.http.get(url).send() => r.map_err(|e| format!("{url} did not answer: {e}"))?,
            _ = term.interrupt() => return Err(stopped()),
        };
        if !response.status().is_success() {
            let why = match response.status().as_u16() {
                401 | 403 => "The address is wrong, or the model is private or gated and needs a login VO does not have.",
                404 => "There is nothing at that address.",
                _ => "Check the address.",
            };
            return Err(format!("{url} answered {}. {why}", response.status()));
        }
        let total = response.content_length();
        let mut file = std::fs::File::create(to).map_err(|e| format!("{}: {e}", to.display()))?;
        let mut stream = response.bytes_stream();
        let (t, mut got, mut shown) = (Instant::now(), 0u64, Instant::now());
        let progress = |got: u64| {
            let rate = got as f64 / 1e6 / t.elapsed().as_secs_f64().max(1e-3);
            match total {
                Some(n) if n > 0 => format!("{} of {} ({:.0} %), {rate:.0} MB/s", size(got), size(n), 100.0 * got as f64 / n as f64),
                _ => format!("{}, {rate:.0} MB/s", size(got)),
            }
        };
        term.say(&format!("Downloading {url} ..."));
        loop {
            let chunk = tokio::select! {
                c = stream.next() => c,
                _ = term.interrupt() => return Err(stopped()),
            };
            let chunk = match chunk {
                Some(Ok(c)) => c,
                Some(Err(e)) => return Err(format!("The download broke off: {e}")),
                None => break,
            };
            file.write_all(&chunk).map_err(|e| format!("{}: {e}", to.display()))?;
            got += chunk.len() as u64;
            if term.raw && shown.elapsed() > Duration::from_millis(200) {
                shown = Instant::now();
                term.out(&format!("\r\x1b[K  {}", progress(got)));
            }
        }
        if term.raw {
            term.out("\r\x1b[K");
        }
        term.say(&format!("  {}", progress(got)));
        if total.is_some_and(|n| n != got) {
            return Err("The download ended early. Try again.".into());
        }
        Ok(())
    }
}

/// The first word and what follows it.
fn split(line: &str) -> (&str, &str) {
    let line = line.trim();
    match line.find(char::is_whitespace) {
        Some(i) => (&line[..i], line[i..].trim_start()),
        None => (line, ""),
    }
}

/// Words, where "double quotes" keep spaces together (paths with spaces).
fn words(text: &str) -> Vec<String> {
    let (mut out, mut word, mut quoted, mut any) = (Vec::new(), String::new(), false, false);
    for c in text.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                any = true;
            }
            c if c.is_whitespace() && !quoted => {
                if any {
                    out.push(std::mem::take(&mut word));
                }
                any = false;
            }
            c => {
                word.push(c);
                any = true;
            }
        }
    }
    if any {
        out.push(word);
    }
    out
}

/// A short name from a file name: "Llama-3.2-1B-Instruct-Q4_K_M.gguf" is "llama-3.2-1b".
fn default_name(file: &str) -> String {
    let mut n = file.to_lowercase();
    if let Some(i) = n.rfind(".gguf") {
        n.truncate(i);
    }
    // The quantization tag and what comes after it.
    for tag in ["q2", "q3", "q4", "q5", "q6", "q8", "iq", "f16", "f32", "fp16", "bf16"] {
        for sep in ['-', '.', '_'] {
            if let Some(i) = n.rfind(&format!("{sep}{tag}")) {
                n.truncate(i);
            }
        }
    }
    for word in ["-instruct", "-chat", "-gguf"] {
        n = n.replace(word, "");
    }
    let n: String = n.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '-' }).collect();
    n.trim_matches('-').to_string()
}

/// What the last word before the cursor could be: a command, a model, or a path for `add`.
fn complete(before: &str, names: &[String]) -> Vec<String> {
    let word = before.rsplit(char::is_whitespace).next().unwrap_or("");
    let earlier: Vec<&str> = before[..before.len() - word.len()].split_whitespace().collect();
    match earlier.as_slice() {
        [] => COMMANDS.iter().map(|c| c.0).filter(|c| c.starts_with(word)).map(String::from).collect(),
        [cmd] if TAKES_MODEL.contains(cmd) => names.iter().filter(|n| n.starts_with(word)).cloned().collect(),
        ["add"] => complete_path(word),
        _ => Vec::new(),
    }
}

/// Folders and .gguf files that start as `word` does.
fn complete_path(word: &str) -> Vec<String> {
    let cut = word.rfind(['/', '\\']).map_or(0, |i| i + 1);
    let (dir, start) = word.split_at(cut);
    let Ok(entries) = std::fs::read_dir(if dir.is_empty() { "." } else { dir }) else { return Vec::new() };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.to_lowercase().starts_with(&start.to_lowercase()) || name.contains(char::is_whitespace) {
            continue;
        }
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            out.push(format!("{dir}{name}/"));
        } else if name.to_lowercase().ends_with(".gguf") {
            out.push(format!("{dir}{name}"));
        }
    }
    out.sort();
    out
}

/// Edit distance, for "did you mean".
fn distance(a: &str, b: &str) -> usize {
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

/// "1.80 GB", or "12 MB" for what is under a tenth of a gigabyte.
fn size(bytes: u64) -> String {
    match bytes as f64 / GB {
        gb if gb >= 0.1 => format!("{gb:.2} GB"),
        _ => format!("{:.1} MB", bytes as f64 / (1 << 20) as f64),
    }
}

/// "3 min 12 s"
fn span(seconds: f64) -> String {
    let s = seconds as u64;
    match (s / 3600, s / 60 % 60, s % 60) {
        (0, 0, s) => format!("{s} s"),
        (0, m, s) => format!("{m} min {s} s"),
        (h, m, _) => format!("{h} h {m} min"),
    }
}

/// Where a model's weights are now.
fn place(m: &ModelState) -> &'static str {
    match (m.state, m.tier) {
        ("ready" | "running" | "draining" | "stopping", _) => "VRAM",
        ("loading", _) => "→ VRAM",
        (_, "ram") => "RAM",
        (_, "→ram") => "→ RAM",
        _ => "disk",
    }
}

/// The models as a table; with a report, also what each has answered.
fn table(s: &State, report: Option<&Report>) -> String {
    let wide = s.models.iter().map(|m| m.name.chars().count()).max().unwrap_or(5).max(5);
    let mut out = format!("{:<wide$}  {:>8}  {:<6}  {:<20}  {:>8}", "model", "size", "where", "state", "VRAM");
    if report.is_some() {
        out += &format!("  {:>8}  {:>11}", "answered", "first token");
    }
    out += "\n";
    for (i, m) in s.models.iter().enumerate() {
        let state = match m.state {
            "running" => format!("answering {}", m.inflight),
            "draining" => "finishing, then out".to_string(),
            "stopping" => "leaving VRAM".to_string(),
            "off" if m.queued > 0 => format!("{} waiting for VRAM", m.queued),
            "off" => "-".to_string(),
            other => other.to_string(),
        };
        let vram = match place(m) {
            "VRAM" | "→ VRAM" => format!("{:.2} GB", m.footprint as f64 / GB),
            _ => String::new(),
        };
        let size = if m.file_bytes > 0 { format!("{:.2} GB", m.file_bytes as f64 / GB) } else { "-".to_string() };
        out += &format!("{:<wide$}  {size:>8}  {:<6}  {state:<20}  {vram:>8}", m.name, place(m));
        if let Some(r) = report.and_then(|r| r.models.get(i)) {
            let first = r.ttft.p50_ms.map_or("-".to_string(), |ms| format!("{:.2} s", ms / 1e3));
            out += &format!("  {:>8}  {first:>11}", r.requests);
        }
        out += "\n";
    }
    for m in s.models.iter().filter(|m| m.error.is_some()) {
        out += &format!("! {}: {}\n", m.name, m.error.as_deref().unwrap_or(""));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_from_file_names() {
        assert_eq!(default_name("Llama-3.2-1B-Instruct-Q4_K_M.gguf"), "llama-3.2-1b");
        assert_eq!(default_name("Qwen2.5-7B-Instruct-Q4_K_M.gguf"), "qwen2.5-7b");
        assert_eq!(default_name("Phi-3.5-mini-instruct.Q8_0.gguf"), "phi-3.5-mini");
        assert_eq!(default_name("my model (v2)-f16.GGUF"), "my-model--v2");
    }

    #[test]
    fn quoted_words() {
        assert_eq!(words(r#"  "C:\My Models\a.gguf"  small "#), [r"C:\My Models\a.gguf", "small"]);
        assert_eq!(words(""), Vec::<String>::new());
        assert_eq!(words(r#"a "" b"#), ["a", "", "b"]);
    }

    #[test]
    fn completes_commands_and_models() {
        let names = vec!["llama3.2-1b".to_string(), "qwen2.5-3b".to_string()];
        assert_eq!(complete("s", &names), ["status", "shutdown"]);
        assert_eq!(complete("", &names).len(), COMMANDS.len());
        assert_eq!(complete("chat q", &names), ["qwen2.5-3b"]);
        assert_eq!(complete("load ", &names), names);
        assert!(complete("models x", &names).is_empty());
        assert!(complete("chat llama3.2-1b h", &names).is_empty());
    }

    #[test]
    fn near_commands() {
        assert_eq!(distance("modles", "models"), 2);
        assert_eq!(distance("stat", "status"), 2);
        assert_eq!(distance("chat", "chat"), 0);
    }

    #[test]
    fn splits_a_command_line() {
        assert_eq!(split("  ask  m \"hi there\" "), ("ask", "m \"hi there\""));
        assert_eq!(split("models"), ("models", ""));
        assert_eq!(span(192.0), "3 min 12 s");
    }
}
