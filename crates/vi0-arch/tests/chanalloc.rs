use vi0_arch::chanalloc::*;

fn ch(chid: u32, runq: u32, privileged: bool) -> Channel {
    Channel {
        chid, engine_type: 0x0F, runq, privileged, vaspace: 0x9000_0001,
        gpfifo_va: 0x1_2345_6000, gpfifo_bytes: 0x1000,
        instance: 0x8000_1000, instance_bytes: 0x1000,
        userd: 0x9000_0200, userd_bytes: 0x200,
        method_buffer: 0x7_0000_0000, method_buffer_bytes: 0x3000,
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64_at(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

#[test]
fn small_values() {
    assert_eq!(AMPERE_CHANNEL_GPFIFO_A, 0xC56F);
    assert_eq!(handle(3), 0xF1F0_0003);
    assert_eq!(flags(&ch(0, 0, false)), 0x0020_0000);
    assert_eq!(flags(&ch(9, 1, true)), 0x0020_1130);
    assert_eq!(internal_flags(false), 0x14);
    assert_eq!(internal_flags(true), 0x15);
    assert_eq!(schedule_params(true), vec![1, 0]);
    assert_eq!(bind_params(0x0F), vec![0x0F, 0, 0, 0]);
    assert_eq!(NVA06F_CTRL_CMD_BIND, 0xA06F_0104);
    assert_eq!(NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, 0xA06F_0103);
}

#[test]
fn alloc_layout() {
    let c = ch(9, 1, true);
    let b = alloc_params(&c);
    assert_eq!(b.len(), ALLOC_PARAMS_LEN);
    assert_eq!(u64_at(&b, 8), c.gpfifo_va);
    assert_eq!(u32_at(&b, 16), 0x200);
    assert_eq!(u32_at(&b, 20), 0x0020_1130);
    assert_eq!(u32_at(&b, 28), 0x9000_0001);
    assert_eq!(u32_at(&b, 128), 0x0F);
    assert_eq!((u64_at(&b, 144), u64_at(&b, 152), u32_at(&b, 160), u32_at(&b, 164)), (c.instance, 0x1000, 2, 1));
    assert_eq!((u64_at(&b, 168), u64_at(&b, 176), u32_at(&b, 184), u32_at(&b, 188)), (c.userd, 0x200, 2, 1));
    assert_eq!((u64_at(&b, 192), u64_at(&b, 200), u32_at(&b, 208), u32_at(&b, 212)), (c.instance, 0x200, 2, 1));
    assert_eq!((u64_at(&b, 216), u64_at(&b, 224), u32_at(&b, 232), u32_at(&b, 236)), (c.method_buffer, 0x3000, 1, 0));
    assert_eq!(u32_at(&b, 244), 0x15);
    assert!(b[248..].iter().all(|&x| x == 0));
}
