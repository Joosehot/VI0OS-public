use vi0_core::openai::*;

#[test]
fn priority_parse() {
    assert_eq!(Priority::parse("HIGH"), Some(Priority::High));
    assert_eq!(Priority::parse("low").map(|p| p.level()), Some(0));
    assert_eq!(Priority::parse("x"), None);
}

#[test]
fn missing_model_is_400() {
    let e = parse_chat(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap_err();
    assert_eq!(e.status, 400);
}

#[test]
fn content_parts_joined() {
    let r = parse_chat(r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url"},{"type":"text","text":"b"}]}]}"#).unwrap();
    assert_eq!(r.messages[0].content, "ab");
    assert_eq!(r.model, "m");
}

#[test]
fn temperature_out_of_range() {
    let e = parse_chat(r#"{"model":"m","temperature":3,"messages":[{"role":"user","content":"hi"}]}"#).unwrap_err();
    assert_eq!(e.status, 400);
}

#[test]
fn error_and_models_json() {
    assert_eq!(
        error_json(&ApiError { status: 429, message: "busy".to_string() }),
        r#"{"error":{"message":"busy","type":"vi0os","code":429}}"#
    );
    assert_eq!(
        models_json(&["a"], 5),
        r#"{"object":"list","data":[{"id":"a","object":"model","created":5,"owned_by":"vi0os"}]}"#
    );
}
