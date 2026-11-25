use vi0_arch::frames::*;

fn usable(start: u64, pages: u64) -> Region {
    Region { start, pages, kind: RegionKind::Usable }
}

#[test]
fn kinds() {
    assert_eq!(uefi_kind(7), RegionKind::Usable);
    assert_eq!(uefi_kind(4), RegionKind::BootServices);
    assert_eq!(uefi_kind(99), RegionKind::Reserved);
    assert!(free_kind(RegionKind::BootServices));
    assert!(!free_kind(RegionKind::Reserved));
}

#[test]
fn overlaps_count_once() {
    let map = [usable(0, 4), Region { start: 0x2000, pages: 4, kind: RegionKind::BootServices }];
    assert_eq!(usable_bytes(&map), 0x6000);
}

#[test]
fn alloc_free_reserve() {
    let map = [usable(0x100000, 256)];
    // Frames end at index 512, so 512 bits = 8 words.
    assert_eq!(bitmap_words(&map), 8);
    let mut bm = vec![0u64; bitmap_words(&map)];
    let mut fa = FrameAllocator::new(&map, &mut bm);
    assert_eq!(fa.free_frames(), 256);
    assert_eq!(fa.alloc(), Some(0x100000));
    assert_eq!(fa.alloc(), Some(0x101000));
    fa.free(0x100000);
    assert_eq!(fa.alloc(), Some(0x100000));
    let a = fa.alloc_contiguous(16, 16).unwrap();
    assert_eq!(a % 0x10000, 0);
    assert!((0..16).all(|i| !fa.is_free(a + i * PAGE)));
    let before = fa.free_frames();
    fa.reserve(0x1F0000, 4);
    assert_eq!(fa.free_frames(), before - 4);
}

#[test]
fn frame_zero_and_exhaustion() {
    let map = [usable(0, 2), Region { start: 0x2000, pages: 4, kind: RegionKind::Reserved }];
    let mut bm = [0u64; 1];
    let mut fa = FrameAllocator::new(&map, &mut bm);
    assert_eq!(fa.alloc(), Some(0x1000));
    assert_eq!(fa.alloc(), None);
}
