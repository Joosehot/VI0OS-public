use vi0_arch::fbcon::*;

const FG: u32 = 0x00E0E0E0;

fn cell_has_fg(px: &[u32], stride: usize, col: usize, row: usize) -> bool {
    (0..GLYPH_H).any(|y| (0..GLYPH_W).any(|x| px[(row * 16 + y) * stride + col * 8 + x] == FG))
}

#[test]
fn glyphs() {
    assert_eq!(glyph(' '), [0u8; 16]);
    assert_ne!(glyph('A'), glyph('B'));
    let mut b = [0x42u8; 16];
    b[0] = 0; b[15] = 0; b[1] = 0x7E; b[14] = 0x7E;
    assert_eq!(glyph('\u{1}'), b);
}

#[test]
fn hi_and_wrap() {
    let mut px = vec![0u32; 640 * 480];
    {
        let mut c = Console::new(&mut px, 640, 480, 640);
        assert_eq!((c.columns(), c.rows()), (80, 30));
        c.write_str("Hi");
        assert_eq!(c.cursor(), (2, 0));
    }
    assert!(cell_has_fg(&px, 640, 0, 0));
    let mut px2 = vec![0u32; 640 * 480];
    let mut c = Console::new(&mut px2, 640, 480, 640);
    c.write_str(&"x".repeat(81));
    assert_eq!(c.cursor(), (1, 1));
}

#[test]
fn scrolls() {
    let mut px = vec![0u32; 640 * 480];
    {
        let mut c = Console::new(&mut px, 640, 480, 640);
        for i in 0..30 { c.write_str(&format!("line{}\n", i)); }
        c.write_str("last");
        assert_eq!(c.cursor(), (4, 29));
    }
    assert!(cell_has_fg(&px, 640, 0, 29));
    assert!(cell_has_fg(&px, 640, 0, 28));
}

#[test]
fn banner() {
    assert!(BANNER.contains("Always on the clock"));
    assert!(banner_lines().iter().all(|l| l.chars().count() <= 60));
}
