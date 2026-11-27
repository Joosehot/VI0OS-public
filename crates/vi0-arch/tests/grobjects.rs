use vi0_arch::grobjects::*;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[test]
fn handles_and_constants() {
    assert_eq!(threed_handle(), 0x9700_0000);
    assert_eq!(compute_handle(), 0xC0DE_C7C0);
    assert_eq!(AMPERE_B, 0xC797);
    assert_eq!(AMPERE_COMPUTE_B, 0xC7C0);
    assert_eq!(GR_ENGINE_TYPE, 1);
}

#[test]
fn threed_request_fields() {
    let r = threed_request(0xC1D0_0001, 0xF1F0_0002);
    assert_eq!(r.len(), 32);
    assert_eq!(words(&r), vec![0xC1D00001, 0xF1F00002, 0x97000000, 0xC797, 0, 0, 0, 0]);
}

#[test]
fn compute_request_fields() {
    let r = compute_request(1, 2);
    assert_eq!(r.len(), 32);
    assert_eq!(words(&r), vec![1, 2, 0xC0DEC7C0, 0xC7C0, 0, 0, 0, 0]);
}

#[test]
fn request_reads_back() {
    let r = threed_request(1, 2);
    let reply = vi0_arch::rmalloc::alloc_reply(&r).unwrap();
    assert_eq!(reply.status, 0);
    assert_eq!(reply.object, 0x9700_0000);
    assert!(reply.params.is_empty());
}
