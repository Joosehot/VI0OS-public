//! The few UEFI interfaces the boot path needs, declared by hand (UEFI 2.x).
#![allow(dead_code)]

pub type Handle = *mut core::ffi::c_void;
pub type Status = usize;
pub const SUCCESS: Status = 0;

#[repr(C)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct SystemTable {
    pub hdr: TableHeader,
    pub firmware_vendor: *const u16,
    pub firmware_revision: u32,
    pub console_in_handle: Handle,
    pub con_in: *mut core::ffi::c_void,
    pub console_out_handle: Handle,
    pub con_out: *mut TextOutput,
    pub standard_error_handle: Handle,
    pub std_err: *mut TextOutput,
    pub runtime_services: *mut core::ffi::c_void,
    pub boot_services: *mut BootServices,
    pub number_of_table_entries: usize,
    pub configuration_table: *mut ConfigurationTable,
}

#[repr(C)]
pub struct ConfigurationTable {
    pub guid: Guid,
    pub table: *mut core::ffi::c_void,
}

#[repr(C)]
pub struct TextOutput {
    pub reset: extern "efiapi" fn(*mut TextOutput, bool) -> Status,
    pub output_string: extern "efiapi" fn(*mut TextOutput, *const u16) -> Status,
    pub test_string: usize,
    pub query_mode: usize,
    pub set_mode: usize,
    pub set_attribute: extern "efiapi" fn(*mut TextOutput, usize) -> Status,
    pub clear_screen: extern "efiapi" fn(*mut TextOutput) -> Status,
}

/// Boot services: the header, then function pointers in the order of the spec.
#[repr(C)]
pub struct BootServices {
    pub hdr: TableHeader,
    pub fns: [usize; 44],
}

pub const GET_MEMORY_MAP: usize = 4;
pub const EXIT_BOOT_SERVICES: usize = 26;
pub const STALL: usize = 28;
pub const SET_WATCHDOG_TIMER: usize = 29;
pub const LOCATE_PROTOCOL: usize = 37;

pub type GetMemoryMap = extern "efiapi" fn(*mut usize, *mut u8, *mut usize, *mut usize, *mut u32) -> Status;
pub type ExitBootServices = extern "efiapi" fn(Handle, usize) -> Status;
pub type Stall = extern "efiapi" fn(usize) -> Status;
pub type SetWatchdogTimer = extern "efiapi" fn(usize, u64, usize, *const u16) -> Status;
pub type LocateProtocol = extern "efiapi" fn(*const Guid, *mut core::ffi::c_void, *mut *mut core::ffi::c_void) -> Status;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Guid(pub u32, pub u16, pub u16, pub [u8; 8]);

pub const GOP_GUID: Guid = Guid(0x9042_a9de, 0x23dc, 0x4a38, [0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a]);
pub const ACPI2_GUID: Guid = Guid(0x8868_e871, 0xe4f1, 0x11d3, [0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81]);

#[repr(C)]
pub struct Gop {
    pub query_mode: usize,
    pub set_mode: usize,
    pub blt: usize,
    pub mode: *mut GopMode,
}

#[repr(C)]
pub struct GopMode {
    pub max_mode: u32,
    pub mode: u32,
    pub info: *mut GopModeInfo,
    pub size_of_info: usize,
    pub frame_buffer_base: u64,
    pub frame_buffer_size: usize,
}

#[repr(C)]
pub struct GopModeInfo {
    pub version: u32,
    pub horizontal_resolution: u32,
    pub vertical_resolution: u32,
    pub pixel_format: u32,
    pub pixel_information: [u32; 4],
    pub pixels_per_scan_line: u32,
}

#[repr(C)]
pub struct MemoryDescriptor {
    pub kind: u32,
    pub physical_start: u64,
    pub virtual_start: u64,
    pub number_of_pages: u64,
    pub attribute: u64,
}

/// Runtime services stay callable after ExitBootServices: the header, then function
/// pointers in the order of the spec.
#[repr(C)]
pub struct RuntimeServices {
    pub hdr: TableHeader,
    pub fns: [usize; 14],
}

pub const RESET_SYSTEM: usize = 10;
pub const RESET_COLD: u32 = 0;
pub const RESET_SHUTDOWN: u32 = 2;
pub type ResetSystem = extern "efiapi" fn(u32, Status, usize, *const core::ffi::c_void) -> !;

impl BootServices {
    /// # Safety
    /// `index` must name a boot service whose type is `F`.
    pub unsafe fn get<F: Copy>(&self, index: usize) -> F {
        core::mem::transmute_copy(&self.fns[index])
    }
}
