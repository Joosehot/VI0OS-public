use vi0_core::json::*;

#[test]
fn unexpected_end_pos() {
    let e = parse("[1,2").unwrap_err();
    assert_eq!(e.pos, 4);
}

#[test]
fn surrogate_pairs() {
    let v = parse("\"\\ud83d\\ude00\"").unwrap();
    assert_eq!(v.as_str(), Some("😀"));
    assert_eq!(parse("\"é\"").unwrap().as_str(), Some("é"));
    assert!(parse("\"\\ud800\"").is_err());
}

#[test]
fn numbers_write() {
    assert_eq!(parse("1e400").unwrap().to_string(), "null");
    let o = obj(vec![("b", num(3.0)), ("a", num(0.1))]);
    assert_eq!(o.to_string(), "{\"b\":3,\"a\":0.1}");
    assert_eq!(parse(&o.to_string()).unwrap(), o);
}

#[test]
fn index_missing() {
    let v = parse("{}").unwrap();
    assert!(v["x"].is_null());
    assert!(v[3].is_null());
}

#[test]
fn depth_limit() {
    let ok = format!("{}{}", "[".repeat(128), "]".repeat(128));
    assert!(parse(&ok).is_ok());
    let bad = format!("{}{}", "[".repeat(129), "]".repeat(129));
    assert!(parse(&bad).is_err());
}

#[test]
fn control_escaped() {
    assert_eq!(str("a\u{1}\n").to_string(), "\"a\\u0001\\n\"");
}
