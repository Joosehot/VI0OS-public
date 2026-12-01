//! The 30 INT2/4 fixes (2026-12-01): every one builds at 4096, 8192 and 16384 (no card needed).
//! The list is the one scripts/run_int24_fixes.ps1 runs; each is the master plus one change.
use vi0_arch::exacttc::{gemm2, Opt2};

fn master() -> Opt2 {
    Opt2 { swizzle: true, stages: 4, spread: true, prefetch: true, midbar: true, raster: 16, serpentine: true, imma_delay: 8, s4: true, ..Default::default() }
}

pub fn fixes() -> Vec<(&'static str, Opt2)> {
    let m = master();
    vec![
        ("I1 stg64", Opt2 { stg64: true, ..m }),
        ("I2 store-ef", Opt2 { store_ef: true, ..m }),
        ("I3 epi-nops 1", Opt2 { epi_nops: 1, ..m }),
        ("I4 serp-imma", Opt2 { serp_imma: true, ..m }),
        ("I4b serp-imma + reuse", Opt2 { serp_imma: true, reuse: true, ..m }),
        ("I5 midbar-at 16", Opt2 { midbar_at: 16, ..m }),
        ("I5b midbar-at 24", Opt2 { midbar_at: 24, ..m }),
        ("I6 spread-where 1", Opt2 { spread_where: 1, ..m }),
        ("I6b spread-where 2", Opt2 { spread_where: 2, ..m }),
        ("I7 early-sb", Opt2 { early_sb: true, ..m }),
        ("R1 imma-delay 4", Opt2 { imma_delay: 4, ..m }),
        ("R2 imma-delay 6", Opt2 { imma_delay: 6, ..m }),
        ("R3 imma-delay 10", Opt2 { imma_delay: 10, ..m }),
        ("R4 imma-delay 12", Opt2 { imma_delay: 12, ..m }),
        ("R5 reuse", Opt2 { reuse: true, ..m }),
        ("R6 raster 8", Opt2 { raster: 8, ..m }),
        ("R7 raster 32", Opt2 { raster: 32, ..m }),
        ("R8 spread-every 3", Opt2 { spread_every: 3, ..m }),
        ("R9 spread-every 4", Opt2 { spread_every: 4, ..m }),
        ("R10 spread-every 6", Opt2 { spread_every: 6, ..m }),
        ("R11 spread-every 8", Opt2 { spread_every: 8, ..m }),
        ("R12 pre-at 8", Opt2 { pre_at: 8, ..m }),
        ("R13 pre-at 24", Opt2 { pre_at: 24, ..m }),
        ("R14 light-stores", Opt2 { light_stores: true, ..m }),
        ("R15 l2", Opt2 { l2: true, ..m }),
        ("R16 jmajor", Opt2 { jmajor: true, ..m }),
        ("R17 xprefetch", Opt2 { xprefetch: true, ..m }),
        ("R18 pad 1", Opt2 { pad: 1, ..m }),
        ("R19 pad 5", Opt2 { pad: 5, ..m }),
        ("R20 no serpentine raster", Opt2 { serpentine: false, ..m }),
    ]
}

#[test]
fn all_thirty_build_at_every_size() {
    let f = fixes();
    assert_eq!(f.len(), 30);
    for (name, o) in f {
        for n in [4096u32, 8192, 16384] {
            let g = gemm2(0x7_0000_0000, 0x7_4000_0000, 0x7_8000_0000, n, n, n / 2, o).unwrap_or_else(|e| panic!("{name} at {n}: {e}"));
            assert!(g.registers <= 255, "{name}: {} registers", g.registers);
            assert!(o.shared_bytes() <= 101376, "{name}: {} bytes of shared memory", o.shared_bytes());
        }
    }
}

/// The new knobs change the code (a knob that changes nothing is not a fix).
#[test]
fn each_new_knob_changes_the_words() {
    let base = gemm2(0x7_0000_0000, 0x7_4000_0000, 0x7_8000_0000, 8192, 8192, 4096, master()).unwrap().words;
    for (name, o) in fixes() {
        let w = gemm2(0x7_0000_0000, 0x7_4000_0000, 0x7_8000_0000, 8192, 8192, 4096, o).unwrap().words;
        assert_ne!(w, base, "{name} leaves the code as it is");
    }
}
