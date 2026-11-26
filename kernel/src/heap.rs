//! The kernel's heap until paging owns memory: a static arena, handed out in
//! power-of-two blocks. A freed block goes on its size's list and is given out
//! again, so a shell that runs for days does not run the arena dry.
//!
//! Only the main flow of the kernel allocates. Interrupt handlers never do, so
//! nothing here needs a lock.
use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;

pub const SIZE: usize = 8 << 20;
/// Block sizes 16 B, 32 B, ... 8 MiB.
const CLASSES: usize = 20;
/// Blocks start on a multiple of their size, up to a page.
const PAGE: usize = 4096;

#[repr(align(4096))]
struct Arena(UnsafeCell<[u8; SIZE]>);
static ARENA: Arena = Arena(UnsafeCell::new([0; SIZE]));
// SAFETY: one CPU, and only the main flow allocates.
unsafe impl Sync for Arena {}

struct State {
    /// The arena is untouched from here on.
    next: usize,
    /// Per size: the first freed block; each freed block holds the address of the next.
    free: [*mut u8; CLASSES],
    live: usize,
}

pub struct Heap(UnsafeCell<State>);
// SAFETY: as for the arena.
unsafe impl Sync for Heap {}

impl Heap {
    pub const fn new() -> Heap {
        Heap(UnsafeCell::new(State { next: 0, free: [core::ptr::null_mut(); CLASSES], live: 0 }))
    }
}

/// The list and the block size for a request.
fn class(l: Layout) -> (usize, usize) {
    let size = l.size().max(l.align()).max(16).next_power_of_two();
    (size.trailing_zeros() as usize - 4, size)
}

unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let (list, size) = class(l);
        if list >= CLASSES {
            return core::ptr::null_mut();
        }
        let s = &mut *self.0.get();
        // A block on a list is aligned to a page at most: enough unless more is asked for.
        let head = s.free[list];
        if !head.is_null() && l.align() <= PAGE {
            s.free[list] = *(head as *mut *mut u8);
            s.live += size;
            return head;
        }
        let base = ARENA.0.get() as usize;
        let start = (base + s.next).next_multiple_of(size.min(PAGE).max(l.align())) - base;
        if start + size > SIZE {
            return core::ptr::null_mut();
        }
        s.next = start + size;
        s.live += size;
        (base + start) as *mut u8
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let (list, size) = class(l);
        let s = &mut *self.0.get();
        s.live -= size;
        *(p as *mut *mut u8) = s.free[list];
        s.free[list] = p;
    }
}

/// Bytes in blocks that are in use, and how far into the arena blocks have been cut.
pub fn used() -> (usize, usize) {
    // SAFETY: read-only, from the main flow.
    let s = unsafe { &*crate::HEAP.0.get() };
    (s.live, s.next)
}
