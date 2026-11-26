//! The boot disk, while the firmware still runs: files are written through the
//! firmware's own file system driver. After ExitBootServices this is gone, and VO
//! has no storage driver of its own yet, so whatever must reach the disk is written
//! before the kernel takes the machine over.
use crate::efi::{self, File, Status};
use alloc::vec::Vec;

pub struct Disk {
    root: *mut File,
    allocate: efi::AllocatePages,
}

/// A path as the firmware wants it: UCS-2 with a zero at the end.
fn wide(path: &str) -> Vec<u16> {
    path.encode_utf16().chain([0]).collect()
}

impl Disk {
    /// The disk the kernel was started from.
    ///
    /// # Safety
    /// Boot services must still run, and `image` must be the handle given to `efi_main`.
    pub unsafe fn open(bs: &efi::BootServices, image: efi::Handle) -> Result<Disk, Status> {
        let protocol: efi::HandleProtocol = bs.get(efi::HANDLE_PROTOCOL);
        let mut found: *mut core::ffi::c_void = core::ptr::null_mut();
        let status = protocol(image, &efi::LOADED_IMAGE_GUID, &mut found);
        if status != efi::SUCCESS || found.is_null() {
            return Err(status);
        }
        let device = (*(found as *mut efi::LoadedImage)).device;
        let status = protocol(device, &efi::FILE_SYSTEM_GUID, &mut found);
        if status != efi::SUCCESS || found.is_null() {
            return Err(status);
        }
        let fs = found as *mut efi::FileSystem;
        let mut root: *mut File = core::ptr::null_mut();
        let status = ((*fs).open_volume)(fs, &mut root);
        if status != efi::SUCCESS || root.is_null() {
            return Err(status);
        }
        Ok(Disk { root, allocate: bs.get(efi::ALLOCATE_PAGES) })
    }

    fn open_at(&self, path: &str, mode: u64, attributes: u64) -> Result<*mut File, Status> {
        let name = wide(path);
        let mut file: *mut File = core::ptr::null_mut();
        // SAFETY: `root` is an open directory of the firmware's, and the name ends in a zero.
        let status = unsafe { ((*self.root).open)(self.root, &mut file, name.as_ptr(), mode, attributes) };
        match status == efi::SUCCESS && !file.is_null() {
            true => Ok(file),
            false => Err(status),
        }
    }

    /// Makes the directory if it is not there.
    pub fn directory(&self, path: &str) -> Result<(), Status> {
        let dir = self.open_at(path, efi::FILE_READ | efi::FILE_WRITE | efi::FILE_CREATE, efi::FILE_DIRECTORY)?;
        // SAFETY: just opened.
        unsafe { ((*dir).close)(dir) };
        Ok(())
    }

    /// True when the file is there.
    pub fn exists(&self, path: &str) -> bool {
        match self.open_at(path, efi::FILE_READ, 0) {
            Ok(file) => {
                // SAFETY: just opened.
                unsafe { ((*file).close)(file) };
                true
            }
            Err(_) => false,
        }
    }

    /// Reads a whole file into pages of its own, which stay the kernel's for good
    /// (a firmware file can be far larger than the kernel's heap). None when the file
    /// is not there; an empty file is an empty slice.
    pub fn read(&self, path: &str) -> Result<Option<&'static [u8]>, Status> {
        let Ok(file) = self.open_at(path, efi::FILE_READ, 0) else { return Ok(None) };
        let mut len = 0u64;
        // SAFETY: an open file. Its length is where the position lands when set to the end.
        let result = unsafe {
            ((*file).set_position)(file, u64::MAX);
            ((*file).get_position)(file, &mut len);
            ((*file).set_position)(file, 0);
            self.read_open(file, len as usize)
        };
        // SAFETY: opened above, closed once.
        unsafe { ((*file).close)(file) };
        result.map(Some)
    }

    /// # Safety
    /// `file` must be open and at its start, and `len` bytes long.
    unsafe fn read_open(&self, file: *mut File, len: usize) -> Result<&'static [u8], Status> {
        if len == 0 {
            return Ok(&[]);
        }
        let mut at = 0u64;
        let status = (self.allocate)(0, efi::LOADER_DATA, len.div_ceil(4096), &mut at);
        if status != efi::SUCCESS || at == 0 {
            return Err(status);
        }
        let mut done = 0;
        while done < len {
            let mut piece = (len - done).min(1 << 20);
            let status = ((*file).read)(file, &mut piece, (at as *mut u8).add(done));
            if status != efi::SUCCESS || piece == 0 {
                return Err(status);
            }
            done += piece;
        }
        Ok(core::slice::from_raw_parts(at as *const u8, len))
    }

    /// Writes the file anew: an older one of the same name is removed first.
    pub fn write(&self, path: &str, data: &[u8]) -> Result<(), Status> {
        if let Ok(old) = self.open_at(path, efi::FILE_READ | efi::FILE_WRITE, 0) {
            // SAFETY: just opened; delete closes it whether it succeeds or not.
            unsafe { ((*old).delete)(old) };
        }
        let file = self.open_at(path, efi::FILE_READ | efi::FILE_WRITE | efi::FILE_CREATE, 0)?;
        let mut result = Ok(());
        // In pieces: some firmware is slow or wrong with one very large write.
        for piece in data.chunks(64 * 1024) {
            let mut len = piece.len();
            // SAFETY: an open file, and `len` bytes at `piece`.
            let status = unsafe { ((*file).write)(file, &mut len, piece.as_ptr()) };
            if status != efi::SUCCESS || len != piece.len() {
                result = Err(status);
                break;
            }
        }
        // SAFETY: an open file; closing writes out what is left.
        unsafe {
            ((*file).flush)(file);
            ((*file).close)(file);
        }
        result
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        // SAFETY: opened in `open`, closed once.
        unsafe { ((*self.root).close)(self.root) };
    }
}
