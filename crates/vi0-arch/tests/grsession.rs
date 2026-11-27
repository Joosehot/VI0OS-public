use vi0_arch::grsession::*;
use vi0_arch::{rmalloc, rmctrl};

struct Fake { script: Vec<Result<Vec<u8>, String>>, calls: Vec<(u32, Vec<u8>)> }
impl vi0_arch::rmsession::Transport for Fake {
    fn call(&mut self, function: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        self.calls.push((function, params.to_vec()));
        self.script.remove(0)
    }
}

fn ctrl(status: u32) -> Vec<u8> {
    let mut v = vec![0u8; 24];
    v[8..12].copy_from_slice(&0x2080_012Bu32.to_le_bytes());
    v[12..16].copy_from_slice(&status.to_le_bytes());
    v
}
/// A zeroed 32-byte alloc reply header with `status` written at byte `at`.
fn alloc_reply_at(at: usize, status: u32) -> Vec<u8> {
    let mut v = vec![0u8; 32];
    v[at..at + 4].copy_from_slice(&status.to_le_bytes());
    v
}
fn req() -> Requests { Requests { promote: vec![1; 5], threed: vec![2; 6], compute: vec![3; 7] } }
fn go(script: Vec<Result<Vec<u8>, String>>) -> (Result<Replies, Error>, Fake, usize) {
    let mut f = Fake { script, calls: vec![] };
    let mut n = 0;
    let r = run(&mut f, &req(), &mut |_| n += 1);
    (r, f, n)
}

#[test]
fn all_ok() {
    let (r, f, n) = go(vec![Ok(ctrl(0)), Ok(vec![0; 32]), Ok(vec![0; 32])]);
    assert_eq!(r, Ok(Replies { promote: ctrl(0), threed: vec![0; 32], compute: vec![0; 32] }));
    assert_eq!(f.calls, vec![(76, vec![1; 5]), (103, vec![2; 6]), (103, vec![3; 7])]);
    assert_eq!(n, 6);
}

#[test]
fn failures() {
    let (r, f, _) = go(vec![Ok(vec![])]);
    assert_eq!((r, f.calls.len()), (Err(Error::Empty { step: Step::Promote }), 1));
    let (r, f, _) = go(vec![Ok(ctrl(0x1F))]);
    let e = rmctrl::Error::Status { status: 0x1F, cmd: 0x2080_012B };
    assert_eq!((r, f.calls.len()), (Err(Error::Control { step: Step::Promote, error: e }), 1));
    let (r, f, _) = go(vec![Ok(ctrl(0)), Ok(vec![0; 31])]);
    let e = rmalloc::Error::TooShort { len: 31, need: 32 };
    assert_eq!((r, f.calls.len()), (Err(Error::Alloc { step: Step::Threed, error: e }), 2));
    let (r, f, _) = go(vec![Ok(ctrl(0)), Ok(vec![0; 32]), Err("down".into())]);
    let e = r.unwrap_err();
    assert_eq!(e, Error::Transport { step: Step::Compute, why: "down".into() });
    assert_eq!(e.to_string(), "compute object (ADA_COMPUTE_A) failed in the transport: down");
    assert_eq!(f.calls.len(), 3);
}

#[test]
fn alloc_status_fails() {
    // Where the reply parser reads the status: the first offset at which a written 0x1F comes
    // back as the reply's status.
    let at = (0..=28).step_by(4).find(|&at| {
        matches!(rmalloc::alloc_reply(&alloc_reply_at(at, 0x1F)), Ok(r) if r.status == 0x1F)
    });
    match at {
        Some(at) => {
            let (r, f, n) = go(vec![Ok(ctrl(0)), Ok(alloc_reply_at(at, 0x1F))]);
            assert_eq!(r, Err(Error::Status { step: Step::Threed, status: 0x1F }));
            assert_eq!(f.calls.len(), 2);
            assert_eq!(n, 4);
        }
        None => {
            // The parser refuses a nonzero status itself; it must still fail the step.
            let (r, f, _) = go(vec![Ok(ctrl(0)), Ok(alloc_reply_at(16, 0x1F))]);
            assert!(matches!(r, Err(Error::Alloc { step: Step::Threed, .. })), "{r:?}");
            assert_eq!(f.calls.len(), 2);
        }
    }
}

#[test]
fn status_error_names_step_and_status() {
    let e = Error::Status { step: Step::Threed, status: 0x1F };
    assert_eq!(
        e.to_string(),
        format!("3D object (ADA_A) allocation returned status 0x0000001f ({})", rmalloc::status_name(0x1F))
    );
}
