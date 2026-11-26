use vi0_arch::gspfw::WprMeta;
use vi0_arch::wprlayout::*;

fn card() -> Inputs {
    Inputs {
        vram_bytes: 0x3_0000_0000,
        vga_workspace: None,
        bootloader_bytes: 32876,
        gsp_image_bytes: 0x244_8000,
        signature_bytes: 4096,
        radix3_address: 0x1000,
        bootloader_address: 0x2000,
        signature_address: 0x3000,
    }
}

#[test]
fn heap_sizes() {
    assert_eq!(heap_bytes(12 << 30), 0x7E0_0000);
    assert_eq!(heap_bytes(1 << 30), 125 << 20);
}

#[test]
fn twelve_gib_layout_and_meta() {
    let l = layout(&card()).unwrap();
    assert_eq!(l, Layout {
        frts: (0x2_FFE0_0000, 0x10_0000),
        boot: (0x2_FFDF_7000, 32876),
        elf: (0x2_FD9A_0000, 0x244_8000),
        heap: (0x2_F5B0_0000, 0x7E0_0000),
        wpr: (0x2_F5A0_0000, 0xA50_0000),
        non_wpr_heap: (0x2_F590_0000, 0x10_0000),
        vga_workspace: (0x2_FFF0_0000, 0x10_0000),
    });
    // In order, not overlapping, below the top.
    let order = [l.non_wpr_heap, l.heap, l.elf, l.boot, l.frts, l.vga_workspace];
    for w in order.windows(2) {
        assert!(w[0].0 + w[0].1 <= w[1].0);
    }
    assert!(l.vga_workspace.0 + l.vga_workspace.1 <= 0x3_0000_0000);
    assert_eq!((l.boot.0 % 0x1000, l.elf.0 % 0x10000, l.heap.0 % 0x10_0000, l.wpr.0 % 0x10_0000), (0, 0, 0, 0));
    assert!(l.wpr.0 + 256 <= l.heap.0);

    let m = meta(&card(), &l);
    assert_eq!(m, WprMeta {
        radix3_addr: 0x1000, radix3_elf_size: 0x244_8000,
        bootloader_addr: 0x2000, bootloader_size: 32876,
        signature_addr: 0x3000, signature_size: 4096,
        rsvd_start: 0x2_F590_0000, non_wpr_heap_offset: 0x2_F590_0000, non_wpr_heap_size: 0x10_0000,
        wpr_start: 0x2_F5A0_0000, heap_offset: 0x2_F5B0_0000, heap_size: 0x7E0_0000,
        fw_offset: 0x2_FD9A_0000, boot_bin_offset: 0x2_FFDF_7000,
        frts_offset: 0x2_FFE0_0000, frts_size: 0x10_0000, wpr_end: 0x2_FFF0_0000,
        fb_size: 0x3_0000_0000, vga_workspace_offset: 0x2_FFF0_0000, vga_workspace_size: 0x10_0000,
        ..Default::default()
    });
}

#[test]
fn too_small_vram() {
    assert!(matches!(layout(&Inputs { vram_bytes: 0x40_0000, ..card() }), Err(Error::TooSmall { .. })));
    assert!(!layout(&Inputs { vram_bytes: 0, ..card() }).unwrap_err().to_string().is_empty());
}
