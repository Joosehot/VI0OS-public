use vi0_arch::launch::*;
use vi0_arch::{dispatch, sm70};

fn word(q: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]])
}

#[test]
fn invalidate() {
    // 1<<29 INC | 1<<16 count | 1<<13 subc 1 | 0x21c>>2 = 0x87; data INSTRUCTION bit 0
    assert_eq!(invalidate_code_words(), Ok(vec![0x2001_2087, 0x0000_0001]));
    assert_eq!(INVALIDATE_SHADER_CACHES, 0x021c);
}

#[test]
fn mark() {
    let mut q = vec![0u8; 256];
    assert_eq!(completion_mark(&mut q, 0x12_3456_7800, 0xCAFE), Ok(()));
    assert_eq!(word(&q, 24), 0x3456_7800);
    // 0x12 upper | 1<<23 enable | 1<<30 one word
    assert_eq!(word(&q, 25), 0x4080_0012);
    assert_eq!(word(&q, 26), 0x0000_CAFE);
    for i in (0..64).filter(|i| !(24..=26).contains(i)) {
        assert_eq!(word(&q, i), 0, "word {i}");
    }
    assert_eq!(completion_mark(&mut vec![0u8; 256], 1u64 << 40, 1), Err(Error::Address { address: 1 << 40 }));
    assert_eq!(completion_mark(&mut vec![0u8; 255], 0, 1), Err(Error::DescriptorLength { len: 255 }));
}

#[test]
fn prepare_cases() {
    let place = Place { code_address: 0x20_0000, descriptor_address: 0x30_0000, compute_class: 0xC9C0, first_on_channel: true, code_is_new: true };
    let job = |program| Job { program, registers: 5, grid: [1, 1, 1], block: [1, 1, 1], mark: None, shared_bytes: 0, barriers: 0, four_word_mark: false };
    let empty: [u32; 0] = [];
    let nop = sm70::nop();
    let six = [0u32; 6];
    assert_eq!(prepare(&job(&empty), &place), Err(Error::EmptyProgram));
    assert_eq!(prepare(&job(&nop), &place), Err(Error::NoExit { opcode: 0x918 }));
    assert_eq!(prepare(&job(&six), &place), Err(Error::ProgramLength { words: 6 }));
    let prog = sm70::store_program(0x1000, 7).unwrap();
    let p = prepare(&job(&prog), &place).unwrap();
    assert_eq!(p.code.len(), 80);
    assert_eq!(p.descriptor.len(), 256);
    let want = [dispatch::init_words(0xC9C0).unwrap(), invalidate_code_words().unwrap(), dispatch::launch_words(0x30_0000).unwrap()].concat();
    assert_eq!(p.commands, want);
    assert!(!describe(&p).is_empty());
}
