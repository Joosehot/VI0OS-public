use vi0_arch::sched::*;

#[test]
fn higher_priority_first() {
    let mut s = Scheduler::new();
    s.spawn("a", TaskKind::Kernel, 1, 0).unwrap();
    s.spawn("b", TaskKind::Kernel, 2, 0).unwrap();
    assert_eq!(s.pick_next(0), Some(TaskId(2)));
}

#[test]
fn aging_beats_priority() {
    let mut s = Scheduler::new();
    s.spawn("a", TaskKind::Kernel, 1, 0).unwrap();
    s.spawn("b", TaskKind::Kernel, 2, 1_500_000_000).unwrap();
    assert_eq!(s.pick_next(1_500_000_000), Some(TaskId(1)));
}

#[test]
fn tick_quantum() {
    let mut s = Scheduler::new();
    s.spawn("a", TaskKind::Kernel, 1, 0).unwrap();
    assert_eq!(s.pick_next(0), Some(TaskId(1)));
    assert!(!s.tick(9_999_999));
    assert!(s.tick(10_000_000));
}

#[test]
fn kill_model_kills_requests() {
    let mut s = Scheduler::new();
    let m = s.spawn("m", TaskKind::Model, 1, 0).unwrap();
    for _ in 0..3 {
        s.spawn("r", TaskKind::Request { model: m }, 1, 0).unwrap();
    }
    let k = s.spawn("k", TaskKind::Kernel, 1, 0).unwrap();
    assert_eq!(
        s.kill(TaskId(1), 5),
        vec![TaskId(1), TaskId(2), TaskId(3), TaskId(4)]
    );
    assert_eq!(s.pick_next(6), Some(k));
    assert!(s
        .spawn("r", TaskKind::Request { model: TaskId(1) }, 1, 6)
        .is_err());
    assert_eq!(s.reap().len(), 4);
    assert_eq!(s.len(), 1);
}
