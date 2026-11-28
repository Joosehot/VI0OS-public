// THE CUBIN: the header and the section table as ptxas 12.4 writes them for sm_89 (read from a
// ptxas file with cuobjdump -elf); the code where .text says, padded to 128 bytes.
use vi0_arch::cubin::{exits, pack, padded_code, Error, Kernel};

fn u16at(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn u32at(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64at(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

#[test]
fn header_sections_and_code() {
    // MOV R0, 1; EXIT.
    let words = [0x0000_7802, 0x0000_0001, 0x0000_0f00, 0x000f_e200, 0x0000_794d, 0, 0x0380_0000, 0x000f_ea00];
    let k = Kernel { name: "k1", words: &words, registers: 24, shared_bytes: 4096, threads: [128, 1, 1], barriers: 1 };
    let f = pack(&k).unwrap();
    assert_eq!(&f[..16], &[0x7f, b'E', b'L', b'F', 2, 1, 1, 0x33, 7, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!((u16at(&f, 16), u16at(&f, 18), u32at(&f, 20)), (2, 190, 124));
    assert_eq!(u32at(&f, 48), 0x0059_0559);
    let (phoff, shoff) = (u64at(&f, 32) as usize, u64at(&f, 40) as usize);
    let (phnum, shnum, shstrndx) = (u16at(&f, 56) as usize, u16at(&f, 60) as usize, u16at(&f, 62) as usize);
    assert_eq!((phnum, shnum, shstrndx), (4, 10, 1));
    let sh = |i: usize| -> (u32, u32, u64, u64, u64, u32, u32, u64) {
        let o = shoff + 64 * i;
        (u32at(&f, o), u32at(&f, o + 4), u64at(&f, o + 8), u64at(&f, o + 24), u64at(&f, o + 32), u32at(&f, o + 40), u32at(&f, o + 44), u64at(&f, o + 48))
    };
    let strs = sh(1).3 as usize;
    let name = |i: usize| -> String {
        let o = strs + sh(i).0 as usize;
        let end = f[o..].iter().position(|&c| c == 0).unwrap();
        String::from_utf8(f[o..o + end].to_vec()).unwrap()
    };
    let names: Vec<String> = (1..shnum).map(name).collect();
    assert_eq!(names, [".shstrtab", ".strtab", ".symtab", ".nv.info", ".nv.info.k1", ".nv.callgraph", ".nv.constant0.k1", ".text.k1", ".nv.shared.k1"]);
    let text = sh(8);
    assert_eq!((text.1, text.2, text.6, text.7), (1, 0x6 | 1 << 20, 24 << 24 | 5, 128));
    assert_eq!(text.3 % 128, 0);
    let code = padded_code(&words);
    assert_eq!(text.4 as usize, code.len() * 4);
    assert_eq!(text.4 % 128, 0);
    for (i, w) in code.iter().enumerate() {
        assert_eq!(u32at(&f, text.3 as usize + 4 * i), *w);
    }
    let shared = sh(9);
    assert_eq!((shared.1, shared.2, shared.4, shared.6), (8, 0x43, 4096, 8));
    assert_eq!(sh(7).4, 0x160);
    // The read-write LOAD carries the shared memory's size.
    let ph = |i: usize| (u32at(&f, phoff + 56 * i), u32at(&f, phoff + 56 * i + 4), u64at(&f, phoff + 56 * i + 40));
    assert_eq!(ph(2), (1, 6, 4096));
    assert_eq!(exits(&words), vec![16]);
}

#[test]
fn refusals() {
    let words = [0x0000_7802, 1, 0x0f00, 0x000f_e200];
    let k = |name, words: &'static [u32], registers| Kernel { name, words, registers, shared_bytes: 0, threads: [32, 1, 1], barriers: 0 };
    assert_eq!(pack(&k("k", &[1, 2, 3], 8)).err(), Some(Error::Words));
    assert_eq!(pack(&k("9k", &[0x794d, 0, 0, 0], 8)).err(), Some(Error::Name));
    assert_eq!(pack(&k("k", &[0x794d, 0, 0, 0], 256)).err(), Some(Error::Registers(256)));
    let w: &'static [u32] = Box::leak(Box::new(words));
    assert_eq!(pack(&k("k", w, 8)).err(), Some(Error::NoExit));
}
