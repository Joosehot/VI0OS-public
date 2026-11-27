// The kernel `vi0os card boot --scheduling` launches must be schedulable by both rules:
// every instruction known to `sm70timed`, no delay the rule cannot express.
use vi0_arch::{sm70, sm70fp, sm70ops, sm70sched, sm70timed};

fn build(block_x: u32) -> Vec<sm70::Inst> {
    let mut l = vec![
        sm70ops::s2r(10, sm70ops::SV_CTAID_X).unwrap(),
        sm70ops::s2r(11, sm70ops::SV_TID_X).unwrap(),
        sm70fp::imad_imm(10, 10, block_x, 11).unwrap(),
        sm70ops::shl_imm(10, 10, 2).unwrap(),
        sm70::mov_imm(0, 0).unwrap(),
        sm70::mov_imm(6, 1.0f32.to_bits()).unwrap(),
        sm70::mov_imm(7, 0.999_999f32.to_bits()).unwrap(),
        sm70::mov_imm(8, 0.5f32.to_bits()).unwrap(),
    ];
    for _ in 0..16 {
        l.push(sm70fp::ffma(6, 6, 7, 8).unwrap());
    }
    l.push(sm70ops::iadd3_imm(0, 0, 1).unwrap());
    l.push(sm70ops::isetp_imm(0, sm70ops::Cmp::Lt, false, 0, 1_000_000).unwrap());
    l.push(sm70ops::bra(-16 * 19, Some((0, false))).unwrap());
    l.push(sm70::mov_imm(2, 0x1540_3000).unwrap());
    l.push(sm70ops::iadd3(2, 2, 10).unwrap());
    l.push(sm70::mov_imm(3, 0).unwrap());
    l.push(sm70::nop());
    l.push(sm70::store_global_32(2, 6, 0).unwrap());
    l.push(sm70::exit());
    l
}

#[test]
fn the_study_s_kernel_schedules_under_both_rules() {
    for block_x in [256u32, 1024] {
        let mut code = build(block_x);
        assert!(code.len() * 16 <= 0x800);
        assert_eq!(sm70timed::targets(&code).unwrap()[26], Some(8), "the branch goes back to the first multiply-add");
        let kinds: Vec<_> = code.iter().map(|i| sm70fp::kind_of(i).expect("a kind")).collect();
        assert_eq!(sm70sched::serial(&kinds).len(), code.len());
        let deps = sm70timed::schedule(&code).unwrap_or_else(|e| panic!("{e}"));
        for (inst, d) in code.iter_mut().zip(&deps) {
            sm70sched::apply(inst, d).unwrap();
        }
        if block_x == 1024 {
            for line in sm70timed::describe(&code).unwrap() {
                std::println!("{line}");
            }
        }
    }
}
