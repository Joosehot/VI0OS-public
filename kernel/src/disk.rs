//! The boot disk, while the firmware still runs: files are written through the
//! firmware's own file system driver. After ExitBootServices this is gone, and VO
//! has no storage driver of its own yet, so whatever must reach the disk is written
//! before the kernel takes the machine over.
use crate::efi::{self, File, Status};
use alloc::vec::Vec;

pub struct Disk {
    root: *mut File,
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
        Ok(Disk { root })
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
