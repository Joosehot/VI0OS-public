use vi0_arch::rmsession::*;

struct Fake { calls: Vec<(u32, usize)>, sent: Vec<Vec<u8>>, script: Vec<Result<Vec<u8>, String>> }
impl Transport for Fake {
    fn call(&mut self, function: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        self.calls.push((function, params.len()));
        self.sent.push(params.to_vec());
        if self.script.is_empty() {
            return Err("no script".into());
        }
        self.script.remove(0)
    }
}

const CLIENT: u32 = 0xc1d0_0001;
const DEVICE: u32 = 0xde1d_0000;

fn device_request() -> Vec<u8> {
    let mut d = vec![0u8; 12];
    d[0..4].copy_from_slice(&CLIENT.to_le_bytes());
    d[4..8].copy_from_slice(&CLIENT.to_le_bytes());
    d[8..12].copy_from_slice(&DEVICE.to_le_bytes());
    d
}
fn reqs() -> Requests {
    Requests { static_info: vec![0; 3], client: vec![0; 4], device: device_request(), subdevice: vec![0; 6] }
}
/// A 32-byte rpc_gsp_rm_alloc_v03_00 reply with paramsSize 0.
fn alloc_reply(status: u32) -> Vec<u8> {
    let mut r = vec![0u8; 32];
    r[16..20].copy_from_slice(&status.to_le_bytes());
    r
}
fn ok_alloc() -> Result<Vec<u8>, String> {
    Ok(alloc_reply(0))
}
fn go(script: Vec<Result<Vec<u8>, String>>) -> (Result<Replies, Error>, Fake, Vec<String>) {
    let mut f = Fake { calls: vec![], sent: vec![], script };
    let mut lines = vec![];
    let r = run(&mut f, &reqs(), &mut |s: &str| lines.push(s.to_string()));
    (r, f, lines)
}
fn refused_at(r: &Result<Replies, Error>, want: Step) -> bool {
    matches!(r, Err(Error::Alloc { step, .. }) | Err(Error::Refused { step, .. }) if *step == want)
}

#[test]
fn names_and_functions() {
    assert_eq!(Step::Device.name(), "device (NV01_DEVICE_0)");
    assert_eq!(Step::Client.function(), 103);
    assert_eq!(Step::StaticInfo.function(), 65);
}

#[test]
fn whole_run() {
    let (r, f, lines) = go(vec![Ok(vec![1]), ok_alloc(), ok_alloc(), ok_alloc()]);
    assert_eq!(
        r,
        Ok(Replies { static_info: vec![1], client: alloc_reply(0), device: alloc_reply(0), subdevice: alloc_reply(0) })
    );
    assert_eq!(f.calls, vec![(65, 3), (103, 4), (103, 12), (103, 6)]);
    assert_eq!(lines.len(), 8);
    assert_eq!(lines[0], "send GET_GSP_STATIC_INFO: 3 bytes");
}

#[test]
fn failure_at_each_step() {
    let steps = [Step::StaticInfo, Step::Client, Step::Device, Step::Subdevice];
    for (i, step) in steps.into_iter().enumerate() {
        let mut s: Vec<_> = (0..i).map(|k| if k == 0 { Ok(vec![9]) } else { ok_alloc() }).collect();
        s.push(Err("timeout".into()));
        let (r, f, _) = go(s);
        assert_eq!(r, Err(Error::Transport { step, why: "timeout".into() }));
        if step == Step::Subdevice {
            assert_eq!(f.calls.len(), 5);
            assert_eq!(f.calls[4].0, 10);
        } else {
            assert_eq!(f.calls.len(), i + 1);
        }
    }
    let (r, _, _) = go(vec![Ok(vec![1]), ok_alloc(), Err("timeout".into())]);
    assert_eq!(r.unwrap_err().to_string(), "device (NV01_DEVICE_0) failed in the transport: timeout");
    let (r, f, _) = go(vec![Ok(vec![])]);
    assert_eq!(r, Err(Error::Empty { step: Step::StaticInfo }));
    assert_eq!(f.calls.len(), 1);
    assert_eq!(r.unwrap_err().to_string(), "GET_GSP_STATIC_INFO got an empty reply");
}

#[test]
fn refused_client_stops() {
    let (r, f, _) = go(vec![Ok(vec![1]), Ok(alloc_reply(0x1f)), ok_alloc(), ok_alloc()]);
    assert!(refused_at(&r, Step::Client), "{r:?}");
    assert_eq!(f.calls.len(), 2);
}

#[test]
fn refused_device_stops() {
    let (r, f, _) = go(vec![Ok(vec![1]), ok_alloc(), Ok(alloc_reply(0x1f)), ok_alloc()]);
    assert!(refused_at(&r, Step::Device), "{r:?}");
    assert_eq!(f.calls.len(), 3);
}

#[test]
fn refused_subdevice_frees_device() {
    let (r, f, lines) = go(vec![Ok(vec![1]), ok_alloc(), ok_alloc(), Ok(alloc_reply(0x1f)), Ok(vec![0; 16])]);
    assert!(refused_at(&r, Step::Subdevice), "{r:?}");
    assert_eq!(f.calls.len(), 5);
    assert_eq!(f.calls[4].0, 10);
    let free = &f.sent[4];
    assert_eq!(free, &vi0_arch::rmalloc::free(CLIENT, 0, DEVICE));
    assert!(lines.iter().any(|l| l.contains("free device")));
}

#[test]
fn empty_subdevice_frees_device() {
    let (r, f, _) = go(vec![Ok(vec![1]), ok_alloc(), ok_alloc(), Ok(vec![])]);
    assert_eq!(r, Err(Error::Empty { step: Step::Subdevice }));
    assert_eq!(f.calls.len(), 5);
    assert_eq!(f.calls[4].0, 10);
}
