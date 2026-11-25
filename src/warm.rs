//! The RAM tier: a GGUF file mapped, prefetched and locked into physical memory.
//! The OS file cache shares these pages, so a worker that reads the file reads RAM.
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

pub struct Pinned {
    _map: Mmap,
    pub bytes: u64,
    /// True when the pages are locked; false when they were only touched in.
    pub locked: bool,
}

pub fn pin(path: &Path) -> Result<Pinned, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: the file is read-only model weights; nobody truncates it while mapped.
    let map = unsafe { Mmap::map(&f) }.map_err(|e| format!("map {}: {e}", path.display()))?;
    let bytes = map.len() as u64;
    let locked = os::prefetch_and_lock(&map);
    if !locked {
        let mut sum = 0u8;
        for i in (0..map.len()).step_by(4096) {
            sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(map.as_ptr().add(i)) });
        }
        std::hint::black_box(sum);
    }
    Ok(Pinned { _map: map, bytes, locked })
}

/// Lets this process lock up to `bytes` of pages.
pub fn reserve(bytes: u64) {
    os::reserve(bytes)
}

/// Drops the file from the OS cache so the next read comes from disk (benchmarks only).
/// Works only while no other handle or map of the file is open.
pub fn purge(path: &Path) -> Result<(), String> {
    os::purge(path)
}

#[cfg(windows)]
mod os {
    use memmap2::Mmap;
    use std::path::Path;
    use windows_sys::Win32::System::Memory::{
        PrefetchVirtualMemory, SetProcessWorkingSetSizeEx, VirtualLock, QUOTA_LIMITS_HARDWS_MAX_DISABLE,
        QUOTA_LIMITS_HARDWS_MIN_DISABLE, WIN32_MEMORY_RANGE_ENTRY,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub fn prefetch_and_lock(map: &Mmap) -> bool {
        let addr = map.as_ptr() as *mut core::ffi::c_void;
        let range = WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: addr, NumberOfBytes: map.len() };
        unsafe {
            PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
            VirtualLock(addr, map.len()) != 0
        }
    }

    pub fn reserve(bytes: u64) {
        let min = (bytes + (64 << 20)) as usize;
        let max = (bytes + (512 << 20)) as usize;
        unsafe {
            SetProcessWorkingSetSizeEx(
                GetCurrentProcess(),
                min,
                max,
                QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
            );
        }
    }

    pub fn purge(path: &Path) -> Result<(), String> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
            .map(drop)
            .map_err(|e| format!("purge {}: {e}", path.display()))
    }
}

#[cfg(unix)]
mod os {
    use memmap2::{Advice, Mmap};
    use std::path::Path;

    pub fn prefetch_and_lock(map: &Mmap) -> bool {
        let _ = map.advise(Advice::WillNeed);
        map.lock().is_ok()
    }

    pub fn reserve(_bytes: u64) {}

    pub fn purge(path: &Path) -> Result<(), String> {
        Err(format!("purge {}: not supported on this OS yet", path.display()))
    }
}
