use vi0_arch::qmd::*;

fn base() -> Launch {
    Launch { program_address: 0x1_0000_0100, grid: [1, 1, 1], block: [32, 1, 1], registers: 8, ..Default::default() }
}

#[test]
fn fixed_fields_and_program() {
    let q = build(&base()).unwrap();
    assert_eq!(q.len(), QMD_BYTES);
    assert_eq!(field(&q, 583, 576), Some(0x30)); // major 3 <<4 | minor 0
    assert_eq!(field(&q, 134, 134), Some(1)); // SM_GLOBAL_CACHING_ENABLE
    assert_eq!(field(&q, 378, 378), Some(1)); // API_VISIBLE_CALL_LIMIT_NO_CHECK
    assert_eq!(field(&q, 1567, 1536), Some(0x100));
    assert_eq!(field(&q, 1584, 1568), Some(1));
    assert_eq!(field(&q, 656, 648), Some(8));
    // smem 0: min/target pick 0 kB -> 0/4+1 = 1, max 100 kB -> 26
    assert_eq!(field(&q, 567, 562), Some(1));
    assert_eq!(field(&q, 662, 657), Some(1));
    assert_eq!(field(&q, 574, 569), Some(26));
}

#[test]
fn rounding() {
    let q = build(&Launch { shared_bytes: 0x101, local_bytes: 0x11, ..base() }).unwrap();
    assert_eq!(field(&q, 561, 544), Some(0x200));
    assert_eq!(field(&q, 759, 736), Some(0x20));
}

#[test]
fn constant_buffer() {
    let q = build(&Launch { constant_buffers: vec![(0, 0x2_0000_1000, 0x100)], ..base() }).unwrap();
    assert_eq!(field(&q, 1055, 1024), Some(0x1000));
    assert_eq!(field(&q, 1072, 1056), Some(2));
    assert_eq!(field(&q, 1087, 1075), Some(0x10));
    assert_eq!(field(&q, 640, 640), Some(1));
    assert_eq!(
        build(&Launch { constant_buffers: vec![(0, 0x2_0000_1000, 0x108)], ..base() }),
        Err(Error::Unaligned { name: "CONSTANT_BUFFER_SIZE", value: 0x108, align: 16 })
    );
}

#[test]
fn errors() {
    assert_eq!(build(&Launch { call_return_stack_bytes: 16, ..base() }), Err(Error::CallReturnStack { bytes: 16 }));
    assert_eq!(
        build(&Launch { registers: 256, ..base() }),
        Err(Error::Field { name: "REGISTER_COUNT_V", value: 256, bits: 8 })
    );
}
