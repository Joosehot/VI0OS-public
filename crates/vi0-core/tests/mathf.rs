use vi0_core::mathf::*;

#[test]
fn cases() {
    assert_eq!(exp(0.0), 1.0);
    assert_eq!(ln(0.0), f64::NEG_INFINITY);
    assert_eq!(sqrt(16.0), 4.0);
    assert_eq!(powf(-2.0, 3.0), -8.0);
    assert_eq!(floor(-1.5), -2.0);
}

#[test]
fn specials() {
    assert_eq!(exp(1000.0), f64::INFINITY);
    assert_eq!(exp(-1000.0), 0.0);
    assert!(exp(f64::NAN).is_nan());
    assert!(ln(-1.0).is_nan());
    assert_eq!(ln(f64::INFINITY), f64::INFINITY);
    assert!(sqrt(-1.0).is_nan());
    assert_eq!(sqrt(0.0), 0.0);
    assert_eq!(sqrt(f64::INFINITY), f64::INFINITY);
    assert_eq!(powf(0.0, 2.0), 0.0);
    assert_eq!(powf(5.0, 0.0), 1.0);
    assert!(powf(-2.0, 0.5).is_nan());
    assert_eq!(abs(-3.0), 3.0);
}

#[test]
fn accuracy() {
    for i in 0..10_000 {
        let t = i as f64 / 9_999.0;
        let x = -700.0 + 1400.0 * t;
        assert!((exp(x) - x.exp()).abs() <= 1e-14 * x.exp(), "exp {x}");
        let y = 10f64.powf(-300.0 + 600.0 * t);
        assert!((ln(y) - y.ln()).abs() <= 1e-14 * y.ln().abs().max(1e-300), "ln {y}");
        assert!((sqrt(y) - y.sqrt()).abs() <= 1e-15 * y.sqrt(), "sqrt {y}");
        let s = -1e4 + 2e4 * t;
        assert!((sin(s) - s.sin()).abs() <= 1e-13, "sin {s}");
        assert!((cos(s) - s.cos()).abs() <= 1e-13, "cos {s}");
        let (a, b) = sin_cos(s);
        assert!((a - s.sin()).abs() <= 1e-13 && (b - s.cos()).abs() <= 1e-13);
        let h = -20.0 + 40.0 * t;
        assert!((tanh(h) - h.tanh()).abs() <= 1e-14, "tanh {h}");
    }
    for k in 0..64 {
        let e = -(k as f64) / 64.0;
        let w = 500000f64.powf(e);
        assert!((powf(500000.0, e) - w).abs() <= 1e-13 * w, "rope {k}");
    }
    assert!((expf(1.0) - 1f32.exp()).abs() <= 1e-6);
    assert!((sqrtf(2.0) - 2f32.sqrt()).abs() <= 1e-6);
}
