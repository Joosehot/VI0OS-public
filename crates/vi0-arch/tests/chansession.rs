use vi0_arch::chansession::*;
use vi0_arch::{rmalloc, rmctrl, rmsession::Transport};

struct Fake { calls: Vec<(u32, Vec<u8>)>, script: Vec<Result<Vec<u8>, String>> }
impl Transport for Fake {
    fn call(&mut self, function: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        self.calls.push((function, params.to_vec()));
        if self.script.is_empty() { Err("no answer".into()) } else { self.script.remove(0) }
    }
}
fn with_status(mut b: Vec<u8>, at: usize, s: u32) -> Vec<u8> { b[at..at + 4].copy_from_slice(&s.to_le_bytes()); b }
fn ok_alloc() -> Vec<u8> { rmalloc::alloc(0xC1D00001, 0x80000000, 0xF1000005, 0xC56F, &[]) }
fn ok_ctrl() -> Vec<u8> { rmctrl::control(0xC1D00001, 0xF1000005, 0xA06F0014, &[0; 4]) }
fn reqs() -> Requests { Requests { channel: ok_alloc(), bind: ok_ctrl(), schedule: ok_ctrl() } }
fn go(script: Vec<Result<Vec<u8>, String>>) -> (Result<Replies, Error>, Vec<u32>, Fake) {
    let mut t = Fake { calls: vec![], script };
    let r = run(&mut t, &reqs(), &mut |_: &str| {});
    let f = t.calls.iter().map(|c| c.0).collect();
    (r, f, t)
}

#[test]
fn names() { assert_eq!(Step::Bind.name(), "NVA06F_CTRL_CMD_BIND"); }

#[test]
fn all_ok() {
    let (r, f, _) = go(vec![Ok(ok_alloc()), Ok(ok_ctrl()), Ok(ok_ctrl())]);
    assert!(r.is_ok());
    assert_eq!(f, [103, 76, 76]);
}

#[test]
fn alloc_refused() {
    let (r, f, _) = go(vec![Ok(with_status(ok_alloc(), 16, 0x1F))]);
    assert!(matches!(r, Err(Error::Alloc { step: Step::Channel, error: rmalloc::Error::Status { status: 0x1F, .. } })));
    assert_eq!(f, [103]);
}

#[test]
fn bind_refused_frees() {
    let (r, f, t) = go(vec![Ok(ok_alloc()), Ok(with_status(ok_ctrl(), 12, 0x56)), Ok(vec![0; 16])]);
    assert!(matches!(r, Err(Error::Control { step: Step::Bind, error: rmctrl::Error::Status { status: 0x56, .. } })));
    assert_eq!(f, [103, 76, 10]);
    assert_eq!(t.calls[2].1, rmalloc::free(0xC1D00001, 0, 0xF1000005));
}

#[test]
fn schedule_transport_free_fails() {
    let (r, f, _) = go(vec![Ok(ok_alloc()), Ok(ok_ctrl()), Err("x".into()), Err("y".into())]);
    assert_eq!(r, Err(Error::Transport { step: Step::Schedule, why: "x".into() }));
    assert_eq!(f, [103, 76, 76, 10]);
}
