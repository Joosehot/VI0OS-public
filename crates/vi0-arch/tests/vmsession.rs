use vi0_arch::vmsession::*;
use vi0_arch::{rmalloc, rmctrl};

struct Fake { calls: Vec<(u32, Vec<u8>)>, answers: Vec<Result<Vec<u8>, String>> }
impl vi0_arch::rmsession::Transport for Fake {
    fn call(&mut self, f: u32, p: &[u8]) -> Result<Vec<u8>, String> {
        self.calls.push((f, p.to_vec()));
        if self.answers.is_empty() { Ok(vec![0; 32]) } else { self.answers.remove(0) }
    }
}
const C: u32 = 0xC1D0_0001; const D: u32 = 0xDE1D_0000; const V: u32 = 0x9000_0001;
fn reqs() -> Requests {
    Requests { client: rmalloc::alloc(C, C, C, 0, &[0; 108]), device: rmalloc::alloc(C, C, D, 0x80, &[0; 56]),
        vaspace: rmalloc::alloc(C, D, V, 0x90f1, &[0; 40]), copy_pdes: rmctrl::control(C, V, 0x90f10106, &[0; 32]) }
}
fn alloc_reply(st: u32) -> Vec<u8> { let mut r = vec![0u8; 32]; r[16..20].copy_from_slice(&st.to_le_bytes()); r }
fn ctrl_reply(st: u32) -> Vec<u8> { let mut r = rmctrl::control(C, V, 0x90f10106, &[]); r[12..16].copy_from_slice(&st.to_le_bytes()); r }
fn go(answers: Vec<Result<Vec<u8>, String>>) -> (Result<Replies, Error>, Fake) {
    let mut t = Fake { calls: vec![], answers };
    let r = run(&mut t, &reqs(), &mut |_: &str| {});
    (r, t)
}
fn fns(t: &Fake) -> Vec<u32> { t.calls.iter().map(|c| c.0).collect() }

#[test]
fn names_and_success() {
    assert_eq!(Step::Vaspace.name(), "address space (FERMI_VASPACE_A)");
    let (r, t) = go(vec![Ok(alloc_reply(0)), Ok(alloc_reply(0)), Ok(alloc_reply(0)), Ok(ctrl_reply(0))]);
    assert_eq!(r.unwrap().copy_pdes, ctrl_reply(0));
    assert_eq!(fns(&t), vec![103, 103, 103, 76]);
}

#[test]
fn failures_free_in_reverse() {
    let (r, t) = go(vec![Ok(alloc_reply(0)), Ok(alloc_reply(0x1F))]);
    assert!(matches!(r, Err(Error::Alloc { step: Step::Device, error: rmalloc::Error::Status { status: 0x1F, .. } })));
    assert_eq!(fns(&t), vec![103, 103, 10]);
    assert_eq!(t.calls[2].1, rmalloc::free(C, 0, C));
    let (r, t) = go(vec![Ok(alloc_reply(0)), Ok(alloc_reply(0)), Ok(alloc_reply(0)), Ok(ctrl_reply(0x56))]);
    assert_eq!(r.unwrap_err(), Error::Control { step: Step::CopyPdes, error: rmctrl::Error::Status { status: 0x56, cmd: 0x90f10106 } });
    assert_eq!(fns(&t), vec![103, 103, 103, 76, 10, 10, 10]);
    assert_eq!(t.calls[4].1, rmalloc::free(C, 0, V));
    assert_eq!(t.calls[5].1, rmalloc::free(C, 0, D));
    let (r, t) = go(vec![Ok(vec![])]);
    assert_eq!(r.unwrap_err(), Error::Empty { step: Step::Client });
    assert_eq!(fns(&t), vec![103]);
}
