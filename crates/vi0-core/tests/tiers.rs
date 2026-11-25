use vi0_core::tiers::*;

const G: u64 = 1 << 30;

fn two() -> TierManager {
    let mut m = TierManager::new(10 * G, 8 * G);
    m.add_model(1, vec![G; 6]);
    m.add_model(2, vec![G; 6]);
    m
}

#[test]
fn a_then_b_evicts_a_to_pinned() {
    let mut m = two();
    let a = m.make_resident(1, 1).unwrap();
    assert_eq!(a.len(), 6);
    assert!(a.iter().all(|x| x.model == 1 && x.from == Tier::Disk && x.to == Tier::Vram));
    let b = m.make_resident(2, 2).unwrap();
    assert_eq!(b.len(), 12);
    for (i, x) in b[..6].iter().enumerate() {
        assert_eq!(*x, Move { model: 1, page: i as u32, from: Tier::Vram, to: Tier::Pinned, bytes: G });
    }
    assert!(b[6..].iter().all(|x| x.model == 2 && x.from == Tier::Disk && x.to == Tier::Vram));
    assert_eq!(m.used(Tier::Pinned), 6 * G);
    assert!(m.resident(2) && !m.resident(1));
    m.lock(2);
    assert_eq!(m.plan_resident(1, 3), Err(TierError::Locked));
    m.unlock(2);
    m.make_resident(1, 4).unwrap();
    assert!(m.resident(1) && !m.resident(2));
    assert!(m.used(Tier::Vram) <= m.capacity(Tier::Vram));
    assert!(m.used(Tier::Pinned) <= m.capacity(Tier::Pinned));
}

#[test]
fn too_big_and_prefetch() {
    let mut m = two();
    m.add_model(3, vec![G; 11]);
    assert_eq!(m.plan_resident(3, 4), Err(TierError::TooBig));
    let mut p = TierManager::new(10 * G, 8 * G);
    p.add_model(1, vec![G; 10]);
    assert_eq!(p.prefetch(1).len(), 8);
    assert_eq!(p.used(Tier::Pinned), 8 * G);
    assert_eq!(p.tier(1, 8), Some(Tier::Disk));
    assert_eq!(p.capacity(Tier::Disk), u64::MAX);
    assert_eq!(p.plan_resident(9, 0), Err(TierError::UnknownModel));
}
