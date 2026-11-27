use vi0_arch::sm70timed::*;
use vi0_arch::sm70sched::Kind;
use vi0_arch::{sm70, sm70fp, sm70ops};

fn u(kind: Kind, r: &[u8], w: &[u8], pr: &[u8]) -> Uses {
    Uses { kind, reads: r.to_vec(), writes: w.to_vec(), pred_reads: pr.to_vec(), pred_writes: vec![] }
}

#[test]
fn uses_cases() {
    assert_eq!(uses(&sm70fp::ffma(4, 1, 2, 3).unwrap()), Ok(u(Kind::Fixed, &[1, 2, 3], &[4], &[])));
    assert_eq!(uses(&sm70::store_global_32(2, 4, 0).unwrap()), Ok(u(Kind::Store, &[2, 3, 4], &[], &[])));
    assert_eq!(uses(&sm70ops::bra(-64, Some((0, false))).unwrap()), Ok(u(Kind::Branch, &[], &[], &[0])));
    assert_eq!(uses(&[0x123, 0, 0, 0]), Err(Error::UnknownOpcode { opcode: 0x123 }));
}

#[test]
fn targets_cases() {
    let code = [sm70::nop(), sm70ops::bra(-32, None).unwrap(), sm70::exit()];
    assert_eq!(targets(&code), Ok(vec![None, Some(0), None]));
    assert_eq!(
        targets(&[sm70ops::bra(32, None).unwrap()]),
        Err(Error::TargetOutside { index: 0, target: 3, len: 1 })
    );
}

#[test]
fn schedule_straight() {
    // MOV (CoupledAlu) -> IADD3 (CoupledAlu) RAW = 4; IADD3 and EXIT get 1.
    let code = [sm70::mov_imm(0, 1).unwrap(), sm70ops::iadd3_imm(1, 0, 2).unwrap(), sm70::exit()];
    let d = schedule(&code).unwrap();
    let delays: Vec<u8> = d.iter().map(|x| x.delay).collect();
    assert_eq!(delays, vec![4, 1, 1]);
    for x in &d {
        assert_eq!((x.wr_bar, x.rd_bar, x.wait_mask, x.yld, x.reuse_mask), (None, None, 0, false, 0));
    }
    let mut c = code;
    apply(&mut c).unwrap();
    assert_eq!(describe(&c).unwrap().len(), 3);
}
