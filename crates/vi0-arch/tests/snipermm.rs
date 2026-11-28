use vi0_arch::fpkernels::Matrices;
use vi0_arch::snipermm::*;
use vi0_arch::tilemm::Tile;

fn mx() -> Matrices {
    Matrices { a: 0, b: 0x10000, c: 0x20000, m: 128, k: 128, n: 128 }
}

fn cfg() -> Config {
    Config { tile: Tile { rows: 8, cols: 8 }, threads: [16, 16], depth: 8, group: 4, stages: 3, pad: 4, timed: None, split: false, interleave: false, banks: false, reuse: false, pin: false, free_ldg: false, stay: false, stores: false, raster: 0, shift_a: false, ports: false, stay_all: false, weak: false, frag2: false, unroll: false, ssb: false, spread: false, early: false, registers_floor: 0, trace: None }
}

#[test]
fn grid_of_one_block() {
    assert_eq!(grid(&mx(), &cfg()), Ok(([1, 1, 1], [256, 1, 1])));
}

#[test]
fn shared_with_three_padded_buffers() {
    assert_eq!(shared_bytes(&mx(), &cfg()), Ok(25360));
}

#[test]
fn operations_at_8192() {
    let m = Matrices { a: 0, b: 0, c: 0, m: 8192, k: 8192, n: 8192 };
    assert_eq!(operations(&m), 1099511627776);
}

#[test]
fn four_stages_refused() {
    let c = Config { stages: 4, ..cfg() };
    assert_eq!(build(&mx(), &c), Err(Error::Depth { depth: 8, group: 4 }));
}

#[test]
fn one_tile_with_three_stages_refused() {
    let m = Matrices { k: 8, ..mx() };
    assert_eq!(build(&m, &cfg()), Err(Error::Shape { what: "k", size: 8, multiple: 16 }));
}
