//! The IMMA and LDSM encoder writes ptxas 12.4's words bit for bit (docs/ref/imma_probe.sass).
use vi0_arch::exacttc::*;

fn words(lo: u64, hi: u64) -> [u32; 4] {
    [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
}

#[test]
fn imma_matches_ptxas() {
    // IMMA.16832.S8.S8 R4, R4.ROW, R8.COL, R12
    assert_eq!(imma_16832_s8(4, 4, 8, 12, false, 0x004f_de00).unwrap(), words(0x0000000804047237, 0x004fde0000405c0c));
    // IMMA.16832.S8.S8 R4, R16.ROW, R10.COL, R4
    assert_eq!(imma_16832_s8(4, 16, 10, 4, false, 0x001f_de00).unwrap(), words(0x0000000a10047237, 0x001fde0000405c04));
    // IMMA.16832.S8.S8.SAT R16, R16.ROW, R10.COL, R4
    assert_eq!(imma_16832_s8(16, 16, 10, 4, true, 0x000f_ee00).unwrap(), words(0x0000000a10107237, 0x000fee0000445c04));
}

#[test]
fn ldsm_matches_ptxas() {
    // LDSM.16.M88.4 R16, [RZ]
    assert_eq!(ldsm_m88(4, 16, 255, 0, 0x000e_2200).unwrap(), words(0x00000000ff10783b, 0x000e220000000200));
    // LDSM.16.M88.2 R10, [0x200]
    assert_eq!(ldsm_m88(2, 10, 255, 0x200, 0x000f_e800).unwrap(), words(0x00020000ff0a783b, 0x000fe80000000100));
}

#[test]
fn bad_registers_are_refused() {
    // docs/ref/imma4_probe.sass (IMMA.16864.S4.S4)
    assert_eq!(imma_16864_s4(4, 4, 8, 12, false, 0x004f_de00).unwrap(), words(0x0000000804047237, 0x004fde000078540c));
    assert_eq!(imma_16864_s4(4, 16, 10, 4, false, 0x001f_de00).unwrap(), words(0x0000000a10047237, 0x001fde0000785404));
    assert_eq!(imma_16864_s4(16, 16, 10, 4, true, 0x000f_ee00).unwrap(), words(0x0000000a10107237, 0x000fee00007c5404));
    assert!(imma_16832_s8(5, 4, 8, 12, false, 0).is_err());
    assert!(imma_16832_s8(4, 4, 9, 12, false, 0).is_err());
    assert!(ldsm_m88(1, 4, 255, 0, 0).is_err());
    assert!(ldsm_m88(4, 6, 255, 0, 0).is_err());
}

#[test]
fn rebuild_words_match_ptxas() {
    // docs/ref/rebuild_probe2.sass and rebuild_probe.sass
    assert_eq!(imad_wide_u32_imm(6, 6, 0x9abcdef1, 0x004f_ca00).unwrap(), words(0x9abcdef106067825, 0x004fca00078e00ff));
    assert_eq!(imad_wide_u32_imm(10, 0, 0x12345678, 0x008f_ca00).unwrap(), words(0x12345678000a7825, 0x008fca00078e00ff));
    assert_eq!(iadd3_carry(4, 4, 6, 0x008f_e400).unwrap(), words(0x0000000604047210, 0x008fe40007f1e0ff));
    assert_eq!(iadd3_carry(6, 6, 13, 0x020f_e400).unwrap(), words(0x0000000d06067210, 0x020fe40007f1e0ff));
    assert_eq!(imad_x_carry(5, 5, 7, 0x000f_e200).unwrap(), words(0x0000000105057824, 0x000fe200000e0607));
    assert_eq!(imad_x_carry(7, 7, 5, 0x000f_e200).unwrap(), words(0x0000000107077824, 0x000fe200000e0605));
    assert_eq!(i2f_s64(9, 4, 0x000e_2400).unwrap(), words(0x0000000400097312, 0x000e240000301400));
    assert_eq!(i2f_s64(6, 6, 0x000e_2400).unwrap(), words(0x0000000600067312, 0x000e240000301400));
    assert_eq!(i2fp_f32_s32(9, 0, 0x000f_c600).unwrap(), words(0x0000000000097245, 0x000fc60000201400));
}

#[test]
fn prmt_and_imma_reuse_match_ptxas() {
    // docs/ref/prmt_reuse_probe.sass
    assert_eq!(prmt_imm(8, 8, 0x40, 9, 0x004f_e400).unwrap(), words(0x0000004008087816, 0x004fe40000000009));
    assert_eq!(prmt_imm(11, 8, 0x5410, 11, 0x000f_ca00).unwrap(), words(0x00005410080b7816, 0x000fca000000000b));
    // IMMA with RZ as C and A .reuse: the scheduling word carries the reuse bit.
    let mut x = imma_16832_s8(24, 12, 16, 248, false, 0x044f_f000).unwrap();
    x[2] = (x[2] & !0xFF) | 0xFF; // C = RZ (the encoder only takes registers)
    assert_eq!(x, words(0x000000100c187237, 0x044ff00000405cff));
    let d = vi0_arch::sm70sched::read(0x044f_f000);
    assert_eq!(d.reuse_mask, 1);
}

#[test]
fn shared32_matches_ptxas() {
    // docs/ref/shared32_probe.sass
    assert_eq!(sts32(0, 7, 0x84, 0x004f_e800).unwrap(), words(0x0000840700007388, 0x004fe80000000800));
    assert_eq!(lds32(9, 0, 0x104, 0x000e_2800).unwrap(), words(0x0001040000097984, 0x000e280000000800));
}

/// STG.E.64 and its evict-first form against ptxas 12.4 (docs/ref/stg64_probe.sass). Word 3 is
/// the caller's scheduling word. Bits 64..70 differ on purpose: ptxas's probe takes the memory
/// descriptor UR4, VO's stores the zero UGPR 63; and bits 76..80 (the memory order): ptxas's weak
/// store against VO's Strong GPU (7), as every VO store (sm70::store_global_32, run on the card).
#[test]
fn stg64_matches_ptxas() {
    let same = |x: [u32; 4], lo: u64, hi: u64| {
        let w = words(lo, hi);
        assert_eq!(x[0], w[0]);
        assert_eq!(x[1], w[1]);
        assert_eq!(x[2] & !0xF03F, w[2] & !0xF03F);
        assert_eq!(x[2] & 0xF03F, 0xE03F);
    };
    same(vi0_arch::sm70::store_global_64(2, 4, 0x80).unwrap(), 0x0000800402007986, 0x000fe8000c101b04);
    same(vi0_arch::sm70::store_global_64(2, 6, 0x7fff8).unwrap(), 0x07fff80602007986, 0x004fe8000c101b04);
    let mut z = vi0_arch::sm70::store_global_64(2, 4, 0x100).unwrap();
    z[2] &= !(0xF << 20); // evict-first (ccshape knob 8192's rule)
    same(z, 0x0001000402007986, 0x000fe8000c001b04);
    assert!(vi0_arch::sm70::store_global_64(2, 5, 0).is_err());
}
