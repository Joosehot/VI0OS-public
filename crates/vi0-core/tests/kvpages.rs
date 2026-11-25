use vi0_core::kvpages::*;

#[test]
fn append_slot_truncate() {
    let mut k = KvPages::new(10, 16);
    assert_eq!(k.create(SeqId(1)), Ok(()));
    assert_eq!(k.append(SeqId(1), 33), Ok(()));
    assert_eq!(k.used_blocks(), 3);
    assert_eq!(k.slot(SeqId(1), 32), Ok((2, 0)));
    assert_eq!(k.slot(SeqId(1), 33), Err(KvError::BadPosition));
    assert_eq!(k.append(SeqId(1), 200), Err(KvError::OutOfBlocks));
    assert_eq!(k.len(SeqId(1)), Some(33));
    assert_eq!(k.truncate(SeqId(1), 16), Ok(()));
    assert_eq!(k.free_blocks(), 9);
}

#[test]
fn fork_and_release() {
    let mut k = KvPages::new(10, 16);
    k.create(SeqId(1)).unwrap();
    k.append(SeqId(1), 20).unwrap();
    assert_eq!(k.fork(SeqId(1), SeqId(2)), Ok(()));
    assert_eq!(k.blocks(SeqId(2)), Some(&[0u32, 2][..]));
    assert_eq!(k.copies(), vec![(1, 2)]);
    assert_eq!(k.copies(), vec![]);
    assert_eq!(k.release(SeqId(1)), Ok(()));
    assert_eq!(k.used_blocks(), 2);
    assert_eq!(k.release(SeqId(2)), Ok(()));
    assert_eq!(k.used_blocks(), 0);
    assert_eq!(k.seqs(), vec![]);
}

#[test]
fn unknown_and_zero_block() {
    let mut k = KvPages::new(4, 8);
    assert_eq!(k.release(SeqId(9)), Err(KvError::UnknownSeq));
    assert_eq!(KvPages::new(4, 0).block_tokens(), 1);
    let mut x: u64 = 7;
    for _ in 0..2000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let s = SeqId((x >> 33) % 5);
        let n = ((x >> 40) % 20) as u32;
        let _ = match (x >> 20) % 5 {
            0 => k.create(s),
            1 => k.append(s, n),
            2 => k.truncate(s, n),
            3 => k.fork(s, SeqId((x >> 50) % 5)),
            _ => k.release(s),
        };
        assert_eq!(k.used_blocks() + k.free_blocks(), 4);
    }
}
