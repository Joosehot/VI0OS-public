use vi0_arch::gspfw::shared_layout;
use vi0_arch::msgq::*;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

#[test]
fn checksum_folds_the_words() {
    assert_eq!(checksum(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]), 3);
    assert_eq!(checksum(&[0u8; 4096]), 0);
}

#[test]
fn counts_the_slots() {
    let q = Queues::new(&shared_layout(0x40000).unwrap());
    assert_eq!(q.count(), 63);
}

#[test]
fn pushes_one_command() {
    let mut shared = vec![0u8; 0x81000];
    let mut q = Queues::new(&shared_layout(0x40000).unwrap());
    assert_eq!(q.push(&mut shared, &[7u8; 100]), Ok(1));
    assert_eq!(checksum(&shared[0x2000..0x3000]), 0);
    assert_eq!(u32_at(&shared, 0x2000 + 36), 0);
    assert_eq!(u32_at(&shared, 0x2000 + 40), 1);
    assert_eq!(&shared[0x2000 + HEADER_LEN..0x2000 + HEADER_LEN + 100], &[7u8; 100][..]);
}

#[test]
fn empty_queue_and_garbage_do_not_panic() {
    let layout = shared_layout(0x40000).unwrap();
    let mut shared = vec![0u8; 0x81000];
    let mut q = Queues::new(&layout);
    assert_eq!(q.pop(&mut shared), Ok(None));

    let mut ones = vec![0xFFu8; 0x81000];
    let _ = q.pop(&mut ones);
    let _ = q.push(&mut ones, &[1, 2, 3]);
    let mut short = vec![0u8; 100];
    assert!(q.push(&mut short, &[1]).is_err());
    let _ = q.pop(&mut short);
    let mut empty: Vec<u8> = Vec::new();
    let _ = q.pop(&mut empty);
    assert!(q.push(&mut shared, &vec![0u8; 16 * PAGE]).is_err());
}
