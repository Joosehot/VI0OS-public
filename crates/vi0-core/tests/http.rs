use vi0_core::http::*;

#[test]
fn get_one_piece() {
    let r = Parser::new().push(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
    assert_eq!(r, vec![Request {
        method: "GET".to_string(),
        path: "/v1/models".to_string(),
        version: 1,
        headers: vec![("host".to_string(), "x".to_string())],
        body: vec![],
    }]);
    assert!(r[0].keep_alive());
    assert_eq!(r[0].header("HOST"), Some("x"));
}

#[test]
fn chunked_body() {
    let r = Parser::new()
        .push(b"POST / HTTP/1.1\r\ntransfer-encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n")
        .unwrap();
    assert_eq!(r[0].body, b"Wikipedia".to_vec());
}

#[test]
fn bytewise_post_and_errors() {
    let mut p = Parser::new();
    let mut out = Vec::new();
    for b in b"POST /a HTTP/1.0\r\ncontent-length: 3\r\n\r\nabc" {
        out.extend(p.push(&[*b]).unwrap());
    }
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].body, b"abc".to_vec());
    assert!(!out[0].keep_alive());
    assert_eq!(p.buffered(), 0);
    assert_eq!(Parser::new().push(b"GET / HTTP/2.0\r\n\r\n"), Err(HttpError::UnsupportedVersion));
}

#[test]
fn writers() {
    assert_eq!(
        response(200, "text/plain", b"hi", true),
        b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 2\r\nconnection: keep-alive\r\n\r\nhi".to_vec()
    );
    assert_eq!(chunk(b"hello"), b"5\r\nhello\r\n".to_vec());
    assert!(chunk(b"").is_empty());
    assert_eq!(sse("a\nb"), "data: a\ndata: b\n\n");
}
