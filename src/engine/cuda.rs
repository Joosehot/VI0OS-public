//! VO's own binding to NVIDIA's driver: the hosted build's whole GPU layer below
//! the engine. The driver library (nvcuda.dll) and the kernel compiler (NVRTC) are
//! loaded at run time and called through the few functions the engine needs; no
//! binding crate stands in between. After the pattern of StrikeUFP's gpu/src/cuda.rs.
//!
//! What this file offers (memory, copies, modules, launches, events) is the surface
//! a bare-metal driver has to offer the engine one day.
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

type R<T> = Result<T, String>;
type Raw = usize;
type Status = i32;

/// Looks functions up in a library that stays loaded for the life of the process.
struct Library(Raw);

#[cfg(windows)]
impl Library {
    fn open(names: &[String]) -> R<Library> {
        use windows_sys::Win32::System::LibraryLoader::{LoadLibraryExA, LOAD_WITH_ALTERED_SEARCH_PATH};
        for name in names {
            let Ok(c) = CString::new(name.as_str()) else { continue };
            // A full path: the library's own folder is searched for what it needs in turn.
            let flags = if name.contains('\\') || name.contains('/') { LOAD_WITH_ALTERED_SEARCH_PATH } else { 0 };
            let handle = unsafe { LoadLibraryExA(c.as_ptr() as *const u8, core::ptr::null_mut(), flags) };
            if !handle.is_null() {
                return Ok(Library(handle as Raw));
            }
        }
        Err(format!("none of {} could be loaded", names.join(", ")))
    }

    /// # Safety
    /// `F` must be the type of the function called `name`.
    unsafe fn get<F: Copy>(&self, name: &str) -> R<F> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let f = GetProcAddress(self.0 as _, c.as_ptr() as *const u8).ok_or(format!("the driver has no function {name}"))?;
        Ok(std::mem::transmute_copy(&f))
    }
}

#[cfg(not(windows))]
impl Library {
    fn open(_: &[String]) -> R<Library> {
        Err("the hosted GPU layer is written for Windows".into())
    }
    unsafe fn get<F: Copy>(&self, name: &str) -> R<F> {
        Err(format!("no function {name}"))
    }
}

/// The driver's functions, by their names in NVIDIA's CUDA driver API.
#[allow(non_snake_case)]
struct Api {
    cuInit: unsafe extern "system" fn(u32) -> Status,
    cuGetErrorName: unsafe extern "system" fn(Status, *mut *const c_char) -> Status,
    cuDeviceGet: unsafe extern "system" fn(*mut i32, i32) -> Status,
    cuDeviceGetName: unsafe extern "system" fn(*mut c_char, i32, i32) -> Status,
    cuDeviceGetAttribute: unsafe extern "system" fn(*mut i32, i32, i32) -> Status,
    cuCtxCreate_v2: unsafe extern "system" fn(*mut Raw, u32, i32) -> Status,
    cuCtxSetCurrent: unsafe extern "system" fn(Raw) -> Status,
    cuModuleLoadData: unsafe extern "system" fn(*mut Raw, *const c_void) -> Status,
    cuModuleGetFunction: unsafe extern "system" fn(*mut Raw, Raw, *const c_char) -> Status,
    cuFuncGetAttribute: unsafe extern "system" fn(*mut i32, i32, Raw) -> Status,
    cuFuncSetAttribute: unsafe extern "system" fn(Raw, i32, i32) -> Status,
    cuMemAlloc_v2: unsafe extern "system" fn(*mut u64, usize) -> Status,
    cuMemFree_v2: unsafe extern "system" fn(u64) -> Status,
    cuMemsetD8_v2: unsafe extern "system" fn(u64, u8, usize) -> Status,
    cuMemcpyHtoD_v2: unsafe extern "system" fn(u64, *const c_void, usize) -> Status,
    cuMemcpyHtoDAsync_v2: unsafe extern "system" fn(u64, *const c_void, usize, Raw) -> Status,
    cuMemcpyDtoHAsync_v2: unsafe extern "system" fn(*mut c_void, u64, usize, Raw) -> Status,
    cuMemHostAlloc: unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> Status,
    cuMemFreeHost: unsafe extern "system" fn(*mut c_void) -> Status,
    cuEventCreate: unsafe extern "system" fn(*mut Raw, u32) -> Status,
    cuEventRecord: unsafe extern "system" fn(Raw, Raw) -> Status,
    cuEventSynchronize: unsafe extern "system" fn(Raw) -> Status,
    cuEventElapsedTime: unsafe extern "system" fn(*mut f32, Raw, Raw) -> Status,
    cuEventDestroy_v2: unsafe extern "system" fn(Raw) -> Status,
    cuLaunchKernel: unsafe extern "system" fn(Raw, u32, u32, u32, u32, u32, u32, u32, Raw, *mut *mut c_void, *mut *mut c_void) -> Status,
    cuStreamSynchronize: unsafe extern "system" fn(Raw) -> Status,
    cuStreamQuery: unsafe extern "system" fn(Raw) -> Status,
}

/// Everything goes on the driver's default stream: the engine is one line of work.
const STREAM: Raw = 0;

// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / _MINOR
const CAPABILITY_MAJOR: i32 = 75;
const CAPABILITY_MINOR: i32 = 76;
// CU_FUNC_ATTRIBUTE_*
const LOCAL_SIZE_BYTES: i32 = 3;
const NUM_REGS: i32 = 4;
const MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
// CU_MEMHOSTALLOC_WRITECOMBINED: the CPU only writes this memory, the GPU reads it.
const WRITE_COMBINED: u32 = 4;
// CU_EVENT_DEFAULT (with timing) / CU_EVENT_BLOCKING_SYNC (the waiting thread sleeps)
const EVENT_DEFAULT: u32 = 0;
const EVENT_BLOCKING: u32 = 1;

thread_local! {
    /// The context this thread has made current, so that it is done once per thread.
    static CURRENT: Cell<Raw> = const { Cell::new(0) };
}

/// An open GPU: the driver, and our context on the device.
pub struct Cuda {
    api: Api,
    context: Raw,
    pub name: String,
    /// The device's compute capability, as in "compute_89".
    pub capability: (i32, i32),
}

impl Cuda {
    pub fn open(device: usize) -> R<Arc<Cuda>> {
        let lib = Library::open(&["nvcuda.dll".to_string()]).map_err(|e| format!("NVIDIA's driver is not installed: {e}"))?;
        macro_rules! api {
            ($($name:ident),* $(,)?) => {
                // SAFETY: the types in `Api` are those of the CUDA driver API.
                Api { $($name: unsafe { lib.get(stringify!($name)) }?),* }
            };
        }
        let api = api!(
            cuInit, cuGetErrorName, cuDeviceGet, cuDeviceGetName, cuDeviceGetAttribute, cuCtxCreate_v2, cuCtxSetCurrent,
            cuModuleLoadData, cuModuleGetFunction, cuFuncGetAttribute, cuFuncSetAttribute, cuMemAlloc_v2, cuMemFree_v2,
            cuMemsetD8_v2, cuMemcpyHtoD_v2, cuMemcpyHtoDAsync_v2, cuMemcpyDtoHAsync_v2, cuMemHostAlloc, cuMemFreeHost,
            cuEventCreate, cuEventRecord, cuEventSynchronize, cuEventElapsedTime, cuEventDestroy_v2, cuLaunchKernel,
            cuStreamSynchronize, cuStreamQuery,
        );
        let mut c = Cuda { api, context: 0, name: String::new(), capability: (0, 0) };
        unsafe {
            c.check("cuInit", (c.api.cuInit)(0))?;
            let mut dev = 0;
            c.check("cuDeviceGet", (c.api.cuDeviceGet)(&mut dev, device as i32))?;
            let mut name = [0 as c_char; 128];
            c.check("cuDeviceGetName", (c.api.cuDeviceGetName)(name.as_mut_ptr(), name.len() as i32, dev))?;
            c.name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let (mut major, mut minor) = (0, 0);
            c.check("cuDeviceGetAttribute", (c.api.cuDeviceGetAttribute)(&mut major, CAPABILITY_MAJOR, dev))?;
            c.check("cuDeviceGetAttribute", (c.api.cuDeviceGetAttribute)(&mut minor, CAPABILITY_MINOR, dev))?;
            c.capability = (major, minor);
            let mut context = 0;
            c.check("cuCtxCreate", (c.api.cuCtxCreate_v2)(&mut context, 0, dev))?;
            c.context = context;
            CURRENT.set(context);
        }
        Ok(Arc::new(c))
    }

    fn check(&self, call: &str, status: Status) -> R<()> {
        if status == 0 {
            return Ok(());
        }
        let mut name: *const c_char = core::ptr::null();
        unsafe { (self.api.cuGetErrorName)(status, &mut name) };
        let name = if name.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(name) }.to_string_lossy() };
        Err(format!("{call}: {name} ({status})"))
    }

    /// Makes our context this thread's, once per thread: the driver keeps one per thread.
    fn bind(&self) -> R<()> {
        if CURRENT.get() != self.context {
            self.check("cuCtxSetCurrent", unsafe { (self.api.cuCtxSetCurrent)(self.context) })?;
            CURRENT.set(self.context);
        }
        Ok(())
    }

    /// Kernels from PTX text.
    pub fn module(self: &Arc<Self>, ptx: &str) -> R<Module> {
        self.bind()?;
        let text = CString::new(ptx).map_err(|_| "the PTX has a zero byte in it")?;
        let mut raw = 0;
        self.check("cuModuleLoadData", unsafe { (self.api.cuModuleLoadData)(&mut raw, text.as_ptr() as *const c_void) })?;
        Ok(Module { raw, cuda: self.clone() })
    }

    /// Device memory, not cleared.
    pub fn alloc(self: &Arc<Self>, bytes: usize) -> R<Mem> {
        self.bind()?;
        let mut ptr = 0;
        self.check("cuMemAlloc", unsafe { (self.api.cuMemAlloc_v2)(&mut ptr, bytes.max(1)) })?;
        Ok(Mem { ptr, cuda: self.clone() })
    }

    pub fn alloc_zeros(self: &Arc<Self>, bytes: usize) -> R<Mem> {
        let mem = self.alloc(bytes)?;
        self.check("cuMemsetD8", unsafe { (self.api.cuMemsetD8_v2)(mem.ptr, 0, bytes.max(1)) })?;
        Ok(mem)
    }

    /// Device memory holding a copy of `bytes` (copied before this returns).
    pub fn upload(self: &Arc<Self>, bytes: &[u8]) -> R<Mem> {
        let mem = self.alloc(bytes.len())?;
        self.check("cuMemcpyHtoD", unsafe { (self.api.cuMemcpyHtoD_v2)(mem.ptr, bytes.as_ptr() as *const c_void, bytes.len()) })?;
        Ok(mem)
    }

    /// Queues a copy to the device.
    ///
    /// # Safety
    /// `src` must stay as it is until the copy has run (`synchronize`, or an event after it),
    /// and `dst` must be device memory with room for it.
    pub unsafe fn htod_async<T: Copy>(&self, dst: u64, src: &[T]) -> R<()> {
        self.bind()?;
        self.check("cuMemcpyHtoDAsync", (self.api.cuMemcpyHtoDAsync_v2)(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), STREAM))
    }

    /// Queues a copy from the device.
    ///
    /// # Safety
    /// `dst` must not be read until the copy has run, and `src` must be device memory of that size.
    pub unsafe fn dtoh_async<T: Copy>(&self, dst: &mut [T], src: u64) -> R<()> {
        self.bind()?;
        self.check("cuMemcpyDtoHAsync", (self.api.cuMemcpyDtoHAsync_v2)(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), STREAM))
    }

    /// Host memory the driver has locked in place, for copies the DMA engine does alone.
    pub fn pinned(self: &Arc<Self>, bytes: usize) -> R<Pinned> {
        self.bind()?;
        let mut ptr = core::ptr::null_mut();
        self.check("cuMemHostAlloc", unsafe { (self.api.cuMemHostAlloc)(&mut ptr, bytes, WRITE_COMBINED) })?;
        Ok(Pinned { ptr: ptr as Raw, bytes, cuda: self.clone() })
    }

    /// A mark in the queue of work. `blocking`: a thread that waits for it sleeps
    /// (for long waits); otherwise it can time the work between two marks.
    pub fn event(self: &Arc<Self>, blocking: bool) -> R<Event> {
        self.bind()?;
        let mut raw = 0;
        self.check("cuEventCreate", unsafe { (self.api.cuEventCreate)(&mut raw, if blocking { EVENT_BLOCKING } else { EVENT_DEFAULT }) })?;
        Ok(Event { raw, cuda: self.clone() })
    }

    /// Queues a kernel. `params` point at the arguments, in the kernel's order.
    pub fn launch(&self, f: &Function, cfg: Launch, params: &mut [*mut c_void]) -> R<()> {
        self.bind()?;
        let ((gx, gy, gz), (bx, by, bz)) = (cfg.grid, cfg.block);
        self.check("cuLaunchKernel", unsafe {
            (self.api.cuLaunchKernel)(f.raw, gx, gy, gz, bx, by, bz, cfg.shared, STREAM, params.as_mut_ptr(), core::ptr::null_mut())
        })
    }

    /// Waits until everything queued has run.
    pub fn synchronize(&self) -> R<()> {
        self.bind()?;
        self.check("cuStreamSynchronize", unsafe { (self.api.cuStreamSynchronize)(STREAM) })
    }

    /// Asks whether the queue is empty. On Windows the asking also hands the
    /// launches the driver was holding back to the GPU.
    pub fn query(&self) {
        if self.bind().is_ok() {
            unsafe { (self.api.cuStreamQuery)(STREAM) };
        }
    }
}

/// The shape of a launch: blocks in the grid, threads in a block, dynamic shared memory.
#[derive(Clone, Copy)]
pub struct Launch {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub shared: u32,
}

/// Loaded kernels. They stay loaded for the life of the process.
pub struct Module {
    raw: Raw,
    cuda: Arc<Cuda>,
}

impl Module {
    pub fn function(&self, name: &str) -> R<Function> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let mut raw = 0;
        self.cuda.check(name, unsafe { (self.cuda.api.cuModuleGetFunction)(&mut raw, self.raw, c.as_ptr()) })?;
        Ok(Function { raw, cuda: self.cuda.clone() })
    }
}

pub struct Function {
    raw: Raw,
    cuda: Arc<Cuda>,
}

impl Function {
    fn attribute(&self, which: i32) -> R<i32> {
        let mut v = 0;
        self.cuda.check("cuFuncGetAttribute", unsafe { (self.cuda.api.cuFuncGetAttribute)(&mut v, which, self.raw) })?;
        Ok(v)
    }

    /// Registers each thread of the kernel uses.
    pub fn num_regs(&self) -> R<i32> {
        self.attribute(NUM_REGS)
    }

    /// Bytes of each thread's values that did not fit in registers.
    pub fn local_size_bytes(&self) -> R<i32> {
        self.attribute(LOCAL_SIZE_BYTES)
    }

    /// Lets a launch ask for more dynamic shared memory than the default 48 KB.
    pub fn set_max_dynamic_shared(&self, bytes: usize) -> R<()> {
        self.cuda.check("cuFuncSetAttribute", unsafe { (self.cuda.api.cuFuncSetAttribute)(self.raw, MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32) })
    }
}

/// Device memory, freed when dropped.
pub struct Mem {
    pub ptr: u64,
    cuda: Arc<Cuda>,
}

impl Drop for Mem {
    fn drop(&mut self) {
        if self.cuda.bind().is_ok() {
            unsafe { (self.cuda.api.cuMemFree_v2)(self.ptr) };
        }
    }
}

/// Locked host memory, freed when dropped.
pub struct Pinned {
    ptr: Raw,
    bytes: usize,
    cuda: Arc<Cuda>,
}

impl Pinned {
    /// The first `len` bytes.
    ///
    /// # Safety
    /// No copy queued from this memory may still be waiting to run.
    pub unsafe fn bytes(&mut self, len: usize) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr as *mut u8, len.min(self.bytes))
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if self.cuda.bind().is_ok() {
            unsafe { (self.cuda.api.cuMemFreeHost)(self.ptr as *mut c_void) };
        }
    }
}

pub struct Event {
    raw: Raw,
    cuda: Arc<Cuda>,
}

impl Event {
    /// Puts the mark at the end of what is queued now.
    pub fn record(&self) -> R<()> {
        self.cuda.bind()?;
        self.cuda.check("cuEventRecord", unsafe { (self.cuda.api.cuEventRecord)(self.raw, STREAM) })
    }

    /// Waits until the work before the mark has run (at once for a mark never recorded).
    pub fn synchronize(&self) -> R<()> {
        self.cuda.bind()?;
        self.cuda.check("cuEventSynchronize", unsafe { (self.cuda.api.cuEventSynchronize)(self.raw) })
    }

    /// Milliseconds of GPU time from this mark to `end`; waits for both.
    pub fn elapsed_ms(&self, end: &Event) -> R<f32> {
        self.synchronize()?;
        end.synchronize()?;
        let mut ms = 0.0;
        self.cuda.check("cuEventElapsedTime", unsafe { (self.cuda.api.cuEventElapsedTime)(&mut ms, self.raw, end.raw) })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.cuda.bind().is_ok() {
            unsafe { (self.cuda.api.cuEventDestroy_v2)(self.raw) };
        }
    }
}

/// Compiles CUDA C to PTX with NVIDIA's run-time compiler (NVRTC, part of the CUDA
/// Toolkit). `arch` is the target, as in "compute_89".
pub fn compile(source: &str, arch: &str) -> R<String> {
    type Program = Raw;
    let mut names: Vec<String> = ["nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_112_0.dll"].iter().map(|n| n.to_string()).collect();
    if let Ok(toolkit) = std::env::var("CUDA_PATH") {
        let in_toolkit: Vec<String> = names.iter().map(|n| format!("{toolkit}\\bin\\{n}")).collect();
        names.extend(in_toolkit);
    }
    let lib = Library::open(&names).map_err(|e| format!("the CUDA Toolkit's kernel compiler was not found ({e}); install the CUDA Toolkit 12"))?;
    // SAFETY: the types are those of the NVRTC API.
    let (create, compile, log_size, log, ptx_size, ptx, destroy) = unsafe {
        (
            lib.get::<unsafe extern "system" fn(*mut Program, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char) -> Status>("nvrtcCreateProgram")?,
            lib.get::<unsafe extern "system" fn(Program, i32, *const *const c_char) -> Status>("nvrtcCompileProgram")?,
            lib.get::<unsafe extern "system" fn(Program, *mut usize) -> Status>("nvrtcGetProgramLogSize")?,
            lib.get::<unsafe extern "system" fn(Program, *mut c_char) -> Status>("nvrtcGetProgramLog")?,
            lib.get::<unsafe extern "system" fn(Program, *mut usize) -> Status>("nvrtcGetPTXSize")?,
            lib.get::<unsafe extern "system" fn(Program, *mut c_char) -> Status>("nvrtcGetPTX")?,
            lib.get::<unsafe extern "system" fn(*mut Program) -> Status>("nvrtcDestroyProgram")?,
        )
    };
    let text = CString::new(source).map_err(|_| "the kernel source has a zero byte in it")?;
    let options = [CString::new(format!("--gpu-architecture={arch}")).map_err(|e| e.to_string())?, CString::new("--use_fast_math").map_err(|e| e.to_string())?];
    let option_ptrs: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
    unsafe {
        let mut program = 0;
        let status = create(&mut program, text.as_ptr(), c"kernels.cu".as_ptr(), 0, core::ptr::null(), core::ptr::null());
        if status != 0 {
            return Err(format!("nvrtcCreateProgram: error {status}"));
        }
        let compiled = compile(program, option_ptrs.len() as i32, option_ptrs.as_ptr());
        // Text out of the compiler: its length first (with the closing zero), then the text.
        let read = |size: unsafe extern "system" fn(Program, *mut usize) -> Status, get: unsafe extern "system" fn(Program, *mut c_char) -> Status| {
            let mut n = 0;
            if size(program, &mut n) != 0 || n == 0 {
                return String::new();
            }
            let mut buf = vec![0u8; n];
            get(program, buf.as_mut_ptr() as *mut c_char);
            String::from_utf8_lossy(&buf[..n - 1]).into_owned()
        };
        let result = match compiled {
            0 => Ok(read(ptx_size, ptx)),
            status => Err(format!("the kernels did not compile (error {status}):\n{}", read(log_size, log))),
        };
        destroy(&mut program);
        result
    }
}
