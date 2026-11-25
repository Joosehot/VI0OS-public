use vi0_core::stats::*;

#[test]
fn percentiles_and_capacity() {
    let mut s = Samples::new(100);
    for i in 1..=100 {
        s.push(i as f64);
    }
    assert_eq!(s.percentile(0.5), Some(51.0));
    assert_eq!(s.percentile(0.95), Some(95.0));
    let mut t = Samples::new(2);
    assert_eq!(t.percentile(0.5), None);
    t.push(1.0);
    t.push(2.0);
    t.push(3.0);
    assert_eq!(t.len(), 2);
    assert_eq!(t.max(), Some(3.0));
    assert_eq!(t.mean(), Some(2.5));
}

#[test]
fn rate_converges_and_halves() {
    let mut r = Rate::new(10.0);
    for s in 0..300u64 {
        r.event(s * 1_000_000_000);
    }
    let now = 299 * 1_000_000_000;
    let v = r.per_second(now);
    assert!(v > 0.9 && v < 1.1, "{v}");
    let h = r.per_second(now + 10_000_000_000);
    assert!((h - v / 2.0).abs() < 1e-9);
}

#[test]
fn event_log() {
    let mut l = EventLog::new(2);
    assert_eq!(l.push(12_340_000_000, "msg"), 1);
    assert_eq!(l.lines()[0], "[   12.34s] msg");
    assert_eq!(l.push(0, "b"), 2);
    assert_eq!(l.push(0, "c"), 3);
    assert_eq!(l.since(0), vec![(2, "b".to_string()), (3, "c".to_string())]);
    assert_eq!(l.last(), Some(3));
}

#[test]
fn formats() {
    assert_eq!(fmt_bytes(512), "512 B");
    assert_eq!(fmt_bytes(1536), "1.5 KiB");
    assert_eq!(fmt_bytes(3 * 1024 * 1024), "3.00 MiB");
    assert_eq!(fmt_ms(0.42), "0.42 ms");
    assert_eq!(fmt_ms(12.0), "12 ms");
    assert_eq!(fmt_ms(1250.0), "1.25 s");
    assert_eq!(fmt_ms(125000.0), "2m 05s");
}
