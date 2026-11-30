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
    assert!(imma_16832_s8(5, 4, 8, 12, false, 0).is_err());
    assert!(imma_16832_s8(4, 4, 9, 12, false, 0).is_err());
    assert!(ldsm_m88(1, 4, 255, 0, 0).is_err());
    assert!(ldsm_m88(4, 6, 255, 0, 0).is_err());
}
