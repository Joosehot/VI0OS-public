use vi0_arch::rmsession::*;

struct Fake { calls: Vec<(u32, usize)>, script: Vec<Result<Vec<u8>, String>> }
impl Transport for Fake {
    fn call(&mut self, function: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        self.calls.push((function, params.len()));
        self.script.remove(0)
    }
}
fn reqs() -> Requests {
    Requests { static_info: vec![0; 3], client: vec![0; 4], device: vec![0; 5], subdevice: vec![0; 6] }
}
fn go(script: Vec<Result<Vec<u8>, String>>) -> (Result<Replies, Error>, Fake, Vec<String>) {
    let mut f = Fake { calls: vec![], script };
    let mut lines = vec![];
    let r = run(&mut f, &reqs(), &mut |s: &str| lines.push(s.to_string()));
    (r, f, lines)
}

#[test]
fn names_and_functions() {
    assert_eq!(Step::Device.name(), "device (NV01_DEVICE_0)");
    assert_eq!(Step::Client.function(), 103);
    assert_eq!(Step::StaticInfo.function(), 65);
}

#[test]
fn whole_run() {
    let (r, f, lines) = go(vec![Ok(vec![1]), Ok(vec![2]), Ok(vec![3]), Ok(vec![4])]);
    assert_eq!(r, Ok(Replies { static_info: vec![1], client: vec![2], device: vec![3], subdevice: vec![4] }));
    assert_eq!(f.calls, vec![(65, 3), (103, 4), (103, 5), (103, 6)]);
    assert_eq!(lines.len(), 8);
    assert_eq!(lines[0], "send GET_GSP_STATIC_INFO: 3 bytes");
}

#[test]
fn failure_at_each_step() {
    let steps = [Step::StaticInfo, Step::Client, Step::Device, Step::Subdevice];
    for (i, step) in steps.into_iter().enumerate() {
        let mut s: Vec<_> = (0..i).map(|_| Ok(vec![9])).collect();
        s.push(Err("timeout".into()));
        let (r, f, _) = go(s);
        assert_eq!(r, Err(Error::Transport { step, why: "timeout".into() }));
        assert_eq!(f.calls.len(), i + 1);
    }
    let (r, _, _) = go(vec![Ok(vec![1]), Ok(vec![2]), Err("timeout".into())]);
    assert_eq!(r.unwrap_err().to_string(), "device (NV01_DEVICE_0) failed in the transport: timeout");
    let (r, f, _) = go(vec![Ok(vec![])]);
    assert_eq!(r, Err(Error::Empty { step: Step::StaticInfo }));
    assert_eq!(f.calls.len(), 1);
    assert_eq!(r.unwrap_err().to_string(), "GET_GSP_STATIC_INFO got an empty reply");
}
