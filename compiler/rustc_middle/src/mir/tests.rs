use rustc_index::IndexVec;
use rustc_span::DUMMY_SP;

use crate::mir::*;

#[test]
fn strictly_dominates() {
    let source_info = SourceInfo::outermost(DUMMY_SP);
    let bb1 = BasicBlock::new(1);
    let mut basic_blocks = BasicBlocks::new(IndexVec::new());
    basic_blocks.as_mut().push(BasicBlockData::new(
        Terminator { source_info, kind: TerminatorKind::goto(bb1) },
        false,
    ));
    basic_blocks.as_mut().push(BasicBlockData::new(
        Terminator { source_info, kind: TerminatorKind::goto(bb1) },
        false,
    ));
    basic_blocks.as_mut()[bb1].statements.push(Statement::new(source_info, StatementKind::Nop));
    basic_blocks.as_mut()[bb1].statements.push(Statement::new(source_info, StatementKind::Nop));

    let start = Location::START;
    let a = bb1.start_location(); // bb1: nop
    let b = a.successor_within_block(); // bb1: nop
    let c = b.successor_within_block(); // bb1: goto bb1
    let d = basic_blocks.dominators();

    assert!(!start.strictly_dominates(start, d));
    assert!(start.strictly_dominates(a, d));
    assert!(start.strictly_dominates(b, d));
    assert!(start.strictly_dominates(c, d));

    assert!(!a.strictly_dominates(a, d));
    assert!(a.strictly_dominates(b, d));
    assert!(a.strictly_dominates(c, d));

    assert!(!b.strictly_dominates(a, d));
    assert!(!b.strictly_dominates(b, d));
    assert!(b.strictly_dominates(c, d));

    assert!(!c.strictly_dominates(a, d));
    assert!(!c.strictly_dominates(b, d));
    assert!(!c.strictly_dominates(c, d));
}
