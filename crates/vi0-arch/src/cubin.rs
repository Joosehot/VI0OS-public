//! A CUBIN: one of VO's hand-assembled SM89 kernels packed as the ELF file NVIDIA's driver loads
//! (`cuModuleLoad` / `cuModuleLoadData`), so that NVIDIA's tools (cuobjdump, nvdisasm, Nsight
//! Compute) can read and run it on NVIDIA's own driver.
//!
//! The layout is the one ptxas 12.4 writes for an sm_89 kernel with no parameters, static shared
//! memory and a barrier (read from such a file, `cuobjdump -elf`):
//! - ELF64, little-endian, OS ABI 0x33 (CUDA), ABI version 7, type EXEC, machine 190 (EM_CUDA),
//!   e_version 124 (the toolkit, 12.4), e_flags 0x590559 (sm_89).
//! - Sections: .shstrtab, .strtab, .symtab, .nv.info (per function: EIATTR_REGCOUNT 0x2f,
//!   EIATTR_MIN_STACK_SIZE 0x12, EIATTR_FRAME_SIZE 0x11), .nv.info.NAME (EIATTR_CUDA_API_VERSION
//!   0x37 = 124, EIATTR_MAXREG_COUNT 0x1b = 255, EIATTR_EXIT_INSTR_OFFSETS 0x1c, EIATTR_MAX_THREADS
//!   0x05), .nv.callgraph, .nv.constant0.NAME (0x160 bytes: the driver's launch values; no
//!   parameters follow), .text.NAME (flags ALLOC | EXECINSTR | barriers << 20, info registers << 24
//!   | the function's symbol, aligned to 128), .nv.shared.NAME (NOBITS, the static shared memory).
//! - Program headers: the header table itself, a read-execute LOAD over the constants and the code,
//!   a read-write LOAD of the shared memory (memory size only), and a LOAD over the header table.
//! An attribute is (format, attribute, 16-bit size, payload): format 4 a sized value, 3 a 16-bit
//! value in the size field.
//!
//! The kernels take no parameters: their addresses are in their instructions, so a CUBIN is made
//! for the addresses its buffers will have.
use alloc::string::String;
use alloc::vec::Vec;

/// The kernel to pack.
pub struct Kernel<'a> {
    /// The function's name (letters, digits, underscores).
    pub name: &'a str,
    /// The code: 4 words an instruction.
    pub words: &'a [u32],
    /// Registers a thread (the launch's count).
    pub registers: u32,
    /// Static shared memory, bytes.
    pub shared_bytes: u32,
    /// Threads a block (x, y, z), written as EIATTR_MAX_THREADS.
    pub threads: [u32; 3],
    /// Block barriers the code uses (BAR.SYNC 0: 1).
    pub barriers: u32,
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Name,
    Words,
    Registers(u32),
    NoExit,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Name => write!(f, "the name must be letters, digits and underscores, not starting with a digit"),
            Error::Words => write!(f, "the code must be 4 words an instruction"),
            Error::Registers(r) => write!(f, "{r} registers a thread: at most 255"),
            Error::NoExit => write!(f, "the code has no EXIT"),
        }
    }
}

const EXIT: u32 = 0x94D;
const BRA: u32 = 0x947;

fn push16(v: &mut Vec<u8>, x: u16) { v.extend_from_slice(&x.to_le_bytes()); }
fn push32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn push64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
fn align(v: &mut Vec<u8>, a: usize) { while v.len() % a != 0 { v.push(0); } }

/// A string table: names at offsets.
struct Strtab { bytes: Vec<u8> }
impl Strtab {
    fn new() -> Strtab { Strtab { bytes: alloc::vec![0] } }
    fn add(&mut self, s: &str) -> u32 {
        let at = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        at
    }
}

/// The code as packed: the kernel's instructions, then `BRA` to itself and NOPs to a multiple of
/// 128 bytes (as ptxas ends a function).
pub fn padded_code(words: &[u32]) -> Vec<u32> {
    let mut w = words.to_vec();
    // BRA to itself: offset -16 bytes (the target is the instruction's own address).
    w.extend_from_slice(&[0x0000_7947, 0xffff_fff0, 0x0383_ffff, 0x000f_c000]);
    while (w.len() * 4) % 128 != 0 {
        w.extend_from_slice(&[0x0000_7918, 0, 0, 0x000f_c000]);
    }
    w
}

/// The byte offsets of the EXITs in the code.
pub fn exits(words: &[u32]) -> Vec<u32> {
    words.chunks(4).enumerate().filter(|(_, c)| c[0] & 0xFFF == EXIT).map(|(i, _)| 16 * i as u32).collect()
}

/// The CUBIN's bytes.
pub fn pack(k: &Kernel) -> Result<Vec<u8>, Error> {
    let ok_name = !k.name.is_empty() && !k.name.as_bytes()[0].is_ascii_digit() && k.name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_');
    if !ok_name {
        return Err(Error::Name);
    }
    if k.words.is_empty() || k.words.len() % 4 != 0 {
        return Err(Error::Words);
    }
    if k.registers > 255 {
        return Err(Error::Registers(k.registers));
    }
    let exit_at = exits(k.words);
    if exit_at.is_empty() {
        return Err(Error::NoExit);
    }
    let _ = BRA;
    let code = padded_code(k.words);
    let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();

    // Section indices.
    const SHSTRTAB: u32 = 1;
    const STRTAB: u32 = 2;
    const SYMTAB: u32 = 3;
    const INFO: u32 = 4;
    const INFO_K: u32 = 5;
    const CALLGRAPH: u32 = 6;
    const CONST0: u32 = 7;
    const TEXT: u32 = 8;
    const SHARED: u32 = 9;
    const SECTIONS: u32 = 10;
    // Symbols: 0 null, 1..4 the sections, 5 the function.
    const FUNC_SYM: u32 = 5;

    let n_text = alloc::format!(".text.{}", k.name);
    let n_info_k = alloc::format!(".nv.info.{}", k.name);
    let n_shared = alloc::format!(".nv.shared.{}", k.name);
    let n_const0 = alloc::format!(".nv.constant0.{}", k.name);
    let mut sh = Strtab::new();
    let s_shstrtab = sh.add(".shstrtab");
    let s_strtab = sh.add(".strtab");
    let s_symtab = sh.add(".symtab");
    let s_info = sh.add(".nv.info");
    let s_text = sh.add(&n_text);
    let s_info_k = sh.add(&n_info_k);
    let s_shared = sh.add(&n_shared);
    let s_const0 = sh.add(&n_const0);
    let s_callgraph = sh.add(".nv.callgraph");
    let mut st = Strtab::new();
    let y_text = st.add(&n_text);
    let y_shared = st.add(&n_shared);
    let y_const0 = st.add(&n_const0);
    let y_callgraph = st.add(".nv.callgraph");
    let y_func = st.add(k.name);

    // .symtab: name, info, other, shndx, value, size.
    let mut symtab = Vec::new();
    let sym = |v: &mut Vec<u8>, name: u32, info: u8, other: u8, shndx: u16, size: u64| {
        push32(v, name);
        v.push(info);
        v.push(other);
        push16(v, shndx);
        push64(v, 0);
        push64(v, size);
    };
    sym(&mut symtab, 0, 0, 0, 0, 0);
    sym(&mut symtab, y_text, 3, 0, TEXT as u16, 0);
    sym(&mut symtab, y_shared, 3, 0, SHARED as u16, 0);
    sym(&mut symtab, y_const0, 3, 0, CONST0 as u16, 0);
    sym(&mut symtab, y_callgraph, 3, 0, CALLGRAPH as u16, 0);
    sym(&mut symtab, y_func, 0x12, 0x10, TEXT as u16, code_bytes.len() as u64);

    // .nv.info: per function.
    let mut info = Vec::new();
    for (attr, val) in [(0x2fu8, k.registers), (0x12, 0), (0x11, 0), (0x12, 0)] {
        info.extend_from_slice(&[0x04, attr]);
        push16(&mut info, 8);
        push32(&mut info, FUNC_SYM);
        push32(&mut info, val);
    }
    // .nv.info.NAME.
    let mut info_k = Vec::new();
    info_k.extend_from_slice(&[0x04, 0x37]);
    push16(&mut info_k, 4);
    push32(&mut info_k, 124);
    info_k.extend_from_slice(&[0x03, 0x1b]);
    push16(&mut info_k, 0xff);
    info_k.extend_from_slice(&[0x04, 0x1c]);
    push16(&mut info_k, 4 * exit_at.len() as u16);
    for e in &exit_at {
        push32(&mut info_k, *e);
    }
    info_k.extend_from_slice(&[0x04, 0x05]);
    push16(&mut info_k, 12);
    for t in k.threads {
        push32(&mut info_k, t);
    }
    // .nv.callgraph: as ptxas writes it for a function that calls nothing.
    let mut callgraph = Vec::new();
    for v in [0u32, 0xffff_ffff, 0, 0xffff_fffe, 0, 0xffff_fffd, 0, 0xffff_fffc] {
        push32(&mut callgraph, v);
    }
    let const0 = alloc::vec![0u8; 0x160];

    // The file: header, then sections in ptxas's order, then section headers, then program headers.
    let mut f = alloc::vec![0u8; 0x40];
    let mut place = |f: &mut Vec<u8>, data: &[u8], a: usize| -> (u64, u64) {
        align(f, a);
        let at = f.len() as u64;
        f.extend_from_slice(data);
        (at, data.len() as u64)
    };
    let p_shstrtab = place(&mut f, &sh.bytes, 1);
    let p_strtab = place(&mut f, &st.bytes, 1);
    let p_symtab = place(&mut f, &symtab, 8);
    let p_info = place(&mut f, &info, 4);
    let p_info_k = place(&mut f, &info_k, 4);
    let p_callgraph = place(&mut f, &callgraph, 4);
    let p_const0 = place(&mut f, &const0, 4);
    let p_text = place(&mut f, &code_bytes, 128);
    align(&mut f, 16);
    let p_shared = (f.len() as u64, k.shared_bytes as u64);
    // Section headers.
    align(&mut f, 8);
    let shoff = f.len() as u64;
    let shdr = |f: &mut Vec<u8>, name: u32, ty: u32, flags: u64, (off, size): (u64, u64), link: u32, info: u32, align: u64, es: u64| {
        push32(f, name);
        push32(f, ty);
        push64(f, flags);
        push64(f, 0);
        push64(f, off);
        push64(f, size);
        push32(f, link);
        push32(f, info);
        push64(f, align);
        push64(f, es);
    };
    shdr(&mut f, 0, 0, 0, (0, 0), 0, 0, 0, 0);
    shdr(&mut f, s_shstrtab, 3, 0, p_shstrtab, 0, 0, 1, 0);
    shdr(&mut f, s_strtab, 3, 0, p_strtab, 0, 0, 1, 0);
    shdr(&mut f, s_symtab, 2, 0, p_symtab, STRTAB, FUNC_SYM, 8, 24);
    shdr(&mut f, s_info, 0x7000_0000, 0, p_info, SYMTAB, 0, 4, 0);
    shdr(&mut f, s_info_k, 0x7000_0000, 0x40, p_info_k, SYMTAB, TEXT, 4, 0);
    shdr(&mut f, s_callgraph, 0x7000_0001, 0, p_callgraph, SYMTAB, 0, 4, 8);
    shdr(&mut f, s_const0, 1, 0x42, p_const0, 0, TEXT, 4, 0);
    shdr(&mut f, s_text, 1, 0x6 | (k.barriers as u64) << 20, p_text, SYMTAB, k.registers << 24 | FUNC_SYM, 128, 0);
    shdr(&mut f, s_shared, 8, 0x43, p_shared, 0, TEXT, 16, 0);
    // Program headers.
    let phoff = f.len() as u64;
    let phnum = 4u64;
    let phdr = |f: &mut Vec<u8>, ty: u32, flags: u32, off: u64, filesz: u64, memsz: u64| {
        push32(f, ty);
        push32(f, flags);
        push64(f, off);
        push64(f, 0);
        push64(f, 0);
        push64(f, filesz);
        push64(f, memsz);
        push64(f, 8);
    };
    let ph_bytes = 56 * phnum;
    let load_start = p_const0.0;
    let load_size = p_text.0 + p_text.1 - load_start;
    phdr(&mut f, 6, 5, phoff, ph_bytes, ph_bytes);
    phdr(&mut f, 1, 5, load_start, load_size, load_size);
    phdr(&mut f, 1, 6, p_shared.0, 0, k.shared_bytes as u64);
    phdr(&mut f, 1, 5, phoff, ph_bytes, ph_bytes);
    // The ELF header.
    let mut h = Vec::new();
    h.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0x33, 7, 0, 0, 0, 0, 0, 0, 0]);
    push16(&mut h, 2);
    push16(&mut h, 190);
    push32(&mut h, 124);
    push64(&mut h, 0);
    push64(&mut h, phoff);
    push64(&mut h, shoff);
    push32(&mut h, 0x0059_0559);
    push16(&mut h, 0x40);
    push16(&mut h, 56);
    push16(&mut h, phnum as u16);
    push16(&mut h, 64);
    push16(&mut h, SECTIONS as u16);
    push16(&mut h, SHSTRTAB as u16);
    f[..0x40].copy_from_slice(&h);
    let _ = INFO;
    let _ = INFO_K;
    Ok(f)
}

/// One line about a packed kernel.
pub fn describe(k: &Kernel) -> String {
    alloc::format!("{}: {} instructions ({} bytes padded to {}), {} registers, {} bytes of shared memory, block {}x{}x{}, {} barrier(s), EXIT at {:?}", k.name, k.words.len() / 4, k.words.len() * 4, padded_code(k.words).len() * 4, k.registers, k.shared_bytes, k.threads[0], k.threads[1], k.threads[2], k.barriers, exits(k.words))
}
