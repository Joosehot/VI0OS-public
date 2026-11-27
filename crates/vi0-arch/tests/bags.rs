use vi0_arch::bags::*;

const L2: Layout = Layout { ticket_bits: 2 };
const L4: Layout = Layout { ticket_bits: 4 };

#[test]
fn place_and_pack() {
    assert_eq!(place(&L2, 17), Ok((1, 2)));
    assert_eq!(place(&L4, 31), Ok((3, 28)));
    assert_eq!(place(&L2, 0), Ok((0, 0)));
    assert_eq!(place(&L2, 63), Ok((3, 30)));
    assert_eq!(pack(&L2, &[1, 2, 3]), Ok(vec![0x39, 0, 0, 0]));
    assert_eq!(pack(&L2, &[4]), Err(Error::Ticket { index: 0, ticket: 4, levels: 4 }));
    let t: Vec<u8> = (0..70).map(|i| (i % 16) as u8).collect();
    let w = pack(&L4, &t).unwrap();
    assert_eq!(w.len(), 12);
    assert_eq!(unpack(&L4, &w, 70), Ok(t));
    let bag = [w[0], w[1], w[2], w[3]];
    assert_eq!(ticket(&L4, &bag, 31), Ok(15));
}

#[test]
fn bad_layouts_and_positions() {
    let l0 = Layout { ticket_bits: 0 };
    let l32 = Layout { ticket_bits: 32 };
    assert_eq!(bag_weights(&l0), Err(Error::TicketBits { bits: 0 }));
    assert_eq!(levels(&l32), Err(Error::TicketBits { bits: 32 }));
    assert_eq!(place(&l0, 1), Err(Error::TicketBits { bits: 0 }));
    assert_eq!(ticket(&l32, &[0; 4], 0), Err(Error::TicketBits { bits: 32 }));
    assert_eq!(row_words(&l0, 10), Err(Error::TicketBits { bits: 0 }));
    assert_eq!(bytes_moved(&l0, 1, 1), Err(Error::TicketBits { bits: 0 }));
    let f = |a: f32, b: f32, c: f32| a.mul_add(b, c);
    assert_eq!(row_sum(&l0, &[0; 4], 1, &[0.0], &[1.0], 1, &f), Err(Error::TicketBits { bits: 0 }));
    assert_eq!(bag_weights(&L2), Ok(64));
    assert_eq!(levels(&L4), Ok(16));
    assert_eq!(ticket(&L2, &[0; 4], 64), Err(Error::Position { position: 64, bag_weights: 64 }));
    assert_eq!(ticket(&L4, &[0; 4], 32), Err(Error::Position { position: 32, bag_weights: 32 }));
}

#[test]
fn sizes() {
    assert_eq!(row_words(&L4, 33), Ok(8));
    assert_eq!(bytes_moved(&L2, 4096, 4096), Ok(4194304));
    assert_eq!(bytes_moved(&L4, 4096, 4096), Ok(8388608));
    assert_eq!(bytes_plain(4096, 4096, 16), 33554432);
    assert_eq!(bytes_plain(4096, 4096, 32), 67108864);
}

#[test]
fn codebooks_and_sums() {
    assert_eq!(nearest(&[0.0, 1.0], 0.5), 0);
    assert_eq!(codebook_uniform(0.0, 1.0, 3), vec![0.0, 0.5, 1.0]);
    let cb = codebook_lloyd(&[0.0, 0.2, 0.1, 10.0, 10.2, 10.1], 2, 5);
    assert!((cb[0] - 0.1).abs() < 1e-5 && (cb[1] - 10.1).abs() < 1e-4);
    let cbk = [-1.5f32, 0.25, 0.7, 3.0];
    let tk: Vec<u8> = (0..100).map(|i| (i * 7 % 4) as u8).collect();
    let bags = pack(&L2, &tk).unwrap();
    let x: Vec<f32> = (0..100).map(|i| i as f32 * 0.37 - 11.0).collect();
    let wts: Vec<f32> = tk.iter().map(|&t| cbk[t as usize]).collect();
    let f = |a: f32, b: f32, c: f32| a.mul_add(b, c);
    for acc in [1u8, 2, 4] {
        let a = row_sum(&L2, &bags, 100, &cbk, &x, acc, &f).unwrap();
        assert_eq!(a.to_bits(), row_sum_plain(&wts, &x, acc, &f).unwrap().to_bits());
    }
    let l = loss(&[3.0, 4.0], &[3.0, 2.0]);
    assert_eq!(l.max_abs, 2.0);
    assert!((l.rms - 2f32.sqrt()).abs() < 1e-6);
}

#[test]
fn row_sum_checks() {
    let cbk = [-1.5f32, 0.25, 0.7, 3.0];
    let tk: Vec<u8> = (0..100).map(|i| (i * 7 % 4) as u8).collect();
    let bags = pack(&L2, &tk).unwrap();
    let x: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let wts: Vec<f32> = tk.iter().map(|&t| cbk[t as usize]).collect();
    let f = |a: f32, b: f32, c: f32| a.mul_add(b, c);
    assert_eq!(row_sum(&L2, &bags[..4], 100, &cbk, &x, 1, &f), Err(Error::TooFewWords { needed: 8, given: 4 }));
    assert_eq!(row_sum(&L2, &bags, 100, &cbk[..3], &x, 1, &f), Err(Error::Codebook { needed: 4, given: 3 }));
    assert_eq!(row_sum(&L2, &bags, 100, &cbk, &x[..99], 1, &f), Err(Error::TooFewValues { needed: 100, given: 99 }));
    assert_eq!(row_sum_plain(&wts, &x[..99], 1, &f), Err(Error::TooFewValues { needed: 100, given: 99 }));
}

#[test]
fn codebook_caps() {
    assert_eq!(codebook_uniform(0.0, 1.0, 300).len(), 256);
    assert_eq!(codebook_lloyd(&[0.0, 1.0, 2.0], 300, 2).len(), 256);
    assert!(codebook_lloyd(&[1.0, 2.0], 0, 3).is_empty());
    let big: Vec<f32> = (0..300).map(|i| i as f32).collect();
    assert_eq!(nearest(&big, 299.0), 255);
    assert_eq!(nearest(&[], 1.0), 0);
}
