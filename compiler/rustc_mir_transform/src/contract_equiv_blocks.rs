//! Runs if
//! - mir-opt-level ≥ 2
//! - debuginfo off
//!
//! Placed after GVN.
//!
//! Contract equivalent basic blocks under the following rules:
//!
//! Exclude the following types of blocks from contracting
//! - is_cleanup is set (these require more invariants, and are on the cold path anyway).
//! - Any statement is not one of StorageLive/Dead, Nop or Assign
//! - There are more than 8 statements
//! - The terminator kind is not one of Goto, Drop (no async), or SwitchInt
//! - It is unreachable
//! Furthermore, GPU target or the presence of any sanitizer means the pass rejects the whole body.
//! The body is left untouched if it has more than 1000 blocks and less than 5% of them would
//! disappear.
//! This heuristic avoids invalidating the cfg cache in cases where the number of contractions is
//! not worth it.
//!
//! Two eligible blocks are then considered to be equivalent if
//! - Their statement kinds match (*).
//! - Their terminator kinds match (*).
//! - The successors must dominate both or neither of the blocks
//! The last rule avoids introducing irreducible control flow.
//! (*) in all cases, we ignore user type annotations and spans.
//!
//! When an equivalence class under the above relation contains more than one block, we replace all
//! but the last block in it by a simple goto jumping to that last block. We chose the last block to
//! avoid jumps to the start block. The blocks are added in the order they appear in the body to the
//! equivalence classes, so the last block in a class with more than one block can never be the
//! start block of the body.

use std::hash::{Hash, Hasher};

use rustc_data_structures::fx::{FxHashMap, FxHasher};
use rustc_middle::mir::*;
use rustc_middle::ty::TyCtxt;
use smallvec::{SmallVec, smallvec};

use crate::PassPolicy;

pub(super) struct ContractEquivBlocks;

impl<'tcx> crate::MirPass<'tcx> for ContractEquivBlocks {
    fn policy(&self, ctx: &crate::PassCtx<'_>) -> PassPolicy {
        PassPolicy::optional(
            ctx.mir_opt_level() >= 2
                && matches!(ctx.opts.debuginfo, rustc_session::config::DebugInfo::None),
        )
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        if tcx.sess.target.is_like_gpu
            || !tcx.sess.sanitizers().is_empty()
            || body.basic_blocks.len() < 2
        {
            return;
        };

        let classes = EquivalenceClasses::construct_classes(body);
        contract_classes(body, classes);
    }
}

struct EquivalenceClass {
    // a vector of basic blocks that are equivalent
    blocks: SmallVec<[BasicBlock; 2]>,
}

impl EquivalenceClass {
    fn new(bb: BasicBlock) -> Self {
        EquivalenceClass { blocks: smallvec![bb] }
    }

    fn try_push<'tcx>(&mut self, bb: BasicBlock, body: &Body<'tcx>) -> bool {
        are_equivalent(self.blocks[0], bb, body).then(|| self.blocks.push(bb)).is_some()
    }

    fn len(&self) -> usize {
        self.blocks.len()
    }
}

struct EquivalenceClasses {
    // a blocks hash points to a vector of equivalence classes
    // each equivalence class is a vector of basic blocks
    map: FxHashMap<u64, SmallVec<[EquivalenceClass; 1]>>,
}

impl<'tcx> EquivalenceClasses {
    fn new(capacity: usize) -> Self {
        EquivalenceClasses {
            map: FxHashMap::with_capacity_and_hasher(capacity, Default::default()),
        }
    }

    fn insert(&mut self, bb: BasicBlock, body: &Body<'tcx>, hash: u64) {
        if let Some(classes) = self.map.get_mut(&hash) {
            for class in classes.iter_mut() {
                if class.try_push(bb, body) {
                    return;
                }
            }
            // if no equivalent class was found, create a new one
            let new_class = EquivalenceClass::new(bb);
            classes.push(new_class);
        } else {
            // if no classes exist for this hash, create a new one
            let new_class = EquivalenceClass::new(bb);
            self.map.insert(hash, smallvec![new_class]);
        }
    }

    fn construct_classes(body: &Body<'tcx>) -> Self {
        let mut equivalence_classes = EquivalenceClasses::new(body.basic_blocks.len());

        for (bb, bb_d) in body.basic_blocks.iter_enumerated() {
            if !fit_for_contracting(bb_d) || !body.basic_blocks.dominators().is_reachable(bb) {
                continue;
            }
            let mut hasher = FxHasher::default();
            bb_d.statements.len().hash(&mut hasher);
            for statement in bb_d.statements.iter() {
                std::mem::discriminant(&statement.kind).hash(&mut hasher);
                match &statement.kind {
                    StatementKind::StorageLive(local) => local.hash(&mut hasher),
                    StatementKind::StorageDead(local) => local.hash(&mut hasher),
                    // in derives for large enums or large match tables, we get a potentially large amount of
                    // blocks that are _x = <...>; goto -> ...
                    // These are distinguished by the following. Otherwise they would be
                    // distinguished in the exact check later which is expensive
                    StatementKind::Assign(assign) => {
                        let (_place, rvalue) = &**assign;
                        if let Rvalue::Use(Operand::Constant(c), _) = rvalue {
                            c.const_.hash(&mut hasher);
                        }
                    }
                    _ => (),
                }
            }

            let terminator = &bb_d.terminator;
            std::mem::discriminant(&terminator.kind).hash(&mut hasher);

            for s in terminator.successors() {
                s.hash(&mut hasher);
            }
            let hash = hasher.finish();
            equivalence_classes.insert(bb, body, hash);
        }
        equivalence_classes
    }
    fn num_blocks_removed(&self) -> usize {
        #[allow(rustc::potential_query_instability)]
        self.map.values().flatten().map(|c| c.len() - 1).sum()
    }
}

fn contract_classes<'tcx>(body: &mut Body<'tcx>, classes: EquivalenceClasses) {
    if body.basic_blocks.len() > 1000 && classes.num_blocks_removed() * 20 < body.basic_blocks.len()
    {
        return;
    };
    // unstable query results is fine with .all
    #[allow(rustc::potential_query_instability)]
    if classes.map.values().all(|classes| classes.iter().all(|class| class.len() == 1)) {
        return;
    };
    let blocks = body.basic_blocks.as_mut();
    // allow unstable because the order of the classes does not affect the final result
    #[allow(rustc::potential_query_instability)]
    for e_classes in classes.map.values() {
        for e_class in e_classes {
            if e_class.len() == 1 {
                continue;
            };
            // link all blocks in a class to the last block. Last block, not first, otherwise we
            // might link to the START_BLOCK
            let last_block_i = *e_class.blocks.last().unwrap(); // Equivalence classes are not empty
            for bb in e_class.blocks.iter().rev().skip(1) {
                blocks[*bb].statements.clear();
                blocks[*bb].terminator.kind = TerminatorKind::goto(last_block_i);
            }
        }
    }
}

fn fit_for_contracting<'tcx>(bb_d: &BasicBlockData<'tcx>) -> bool {
    //reject cleanup as they are on the cold path anyway and need more invariants
    if bb_d.is_cleanup {
        return false;
    }
    if bb_d.statements.len() > 8 {
        return false;
    }
    for statement in bb_d.statements.iter() {
        match statement.kind {
            StatementKind::StorageLive { .. } => (),
            StatementKind::StorageDead { .. } => (),
            StatementKind::Nop => (),
            StatementKind::Assign { .. } => (),
            _ => return false,
        }
    }
    match bb_d.terminator.kind {
        TerminatorKind::Goto { .. } => true,
        TerminatorKind::Drop { drop, .. } => !drop.is_some(),
        TerminatorKind::SwitchInt { .. } => true,
        _ => false,
    }
}

fn are_equivalent<'tcx>(bb1: BasicBlock, bb2: BasicBlock, body: &Body<'tcx>) -> bool {
    let bb1_d = &body.basic_blocks[bb1];
    let bb2_d = &body.basic_blocks[bb2];
    if bb1_d.statements.len() != bb2_d.statements.len() {
        return false;
    }

    if bb1_d
        .statements
        .iter()
        .zip(bb2_d.statements.iter())
        .any(|(s1, s2)| !statements_match(&s1.kind, &s2.kind))
    {
        return false;
    }

    let bb1_terminator = &bb1_d.terminator;
    let bb2_terminator = &bb2_d.terminator;

    let terminators_match = match (&bb1_terminator.kind, &bb2_terminator.kind) {
        (
            TerminatorKind::SwitchInt { discr: Operand::Constant(c1), targets: targets1 },
            TerminatorKind::SwitchInt { discr: Operand::Constant(c2), targets: targets2 },
        ) => c1.const_ == c2.const_ && targets1 == targets2,
        (tk1, tk2) => tk1 == tk2,
    };
    if !terminators_match {
        return false;
    }

    let dominators = body.basic_blocks.dominators();

    for s in bb1_terminator.successors() {
        // we filter out unreachable blocks earlier, so dominates() cannot panic here
        let s_dom_bb1 = dominators.dominates(s, bb1);
        let s_dom_bb2 = dominators.dominates(s, bb2);
        if s_dom_bb1 != s_dom_bb2 {
            return false;
        }
    }

    true
}

fn statements_match<'tcx>(s1: &StatementKind<'tcx>, s2: &StatementKind<'tcx>) -> bool {
    match (s1, s2) {
        (StatementKind::Assign(assign1), StatementKind::Assign(assign2)) => {
            let (place1, rvalue1) = &**assign1;
            let (place2, rvalue2) = &**assign2;
            place1 == place2
                && match (rvalue1, rvalue2) {
                    (
                        Rvalue::Use(Operand::Constant(c1), r1),
                        Rvalue::Use(Operand::Constant(c2), r2),
                    ) => c1.const_ == c2.const_ && r1 == r2,
                    (
                        Rvalue::Repeat(Operand::Constant(c1), co1),
                        Rvalue::Repeat(Operand::Constant(c2), co2),
                    ) => c1.const_ == c2.const_ && co1 == co2,
                    (
                        Rvalue::Cast(k1, Operand::Constant(c1), ty1),
                        Rvalue::Cast(k2, Operand::Constant(c2), ty2),
                    ) => c1.const_ == c2.const_ && k1 == k2 && ty1 == ty2,
                    (Rvalue::BinaryOp(b1, box1), Rvalue::BinaryOp(b2, box2)) => {
                        let (lhs1, rhs1) = &**box1;
                        let (lhs2, rhs2) = &**box2;
                        let lhs_match = match (lhs1, lhs2) {
                            (Operand::Constant(c1), Operand::Constant(c2)) => {
                                c1.const_ == c2.const_
                            }
                            _ => lhs1 == lhs2,
                        };
                        let rhs_match = match (rhs1, rhs2) {
                            (Operand::Constant(c1), Operand::Constant(c2)) => {
                                c1.const_ == c2.const_
                            }
                            _ => rhs1 == rhs2,
                        };
                        b1 == b2 && lhs_match && rhs_match
                    }
                    (
                        Rvalue::UnaryOp(u1, Operand::Constant(c1)),
                        Rvalue::UnaryOp(u2, Operand::Constant(c2)),
                    ) => c1.const_ == c2.const_ && u1 == u2,
                    (Rvalue::Aggregate(box1, os1), Rvalue::Aggregate(box2, os2)) => {
                        let agg1 = &**box1;
                        let agg2 = &**box2;
                        let len_match = os1.len() == os2.len();
                        let operands_pw_match =
                            os1.iter().zip(os2.iter()).all(|(o1, o2)| match (o1, o2) {
                                (Operand::Constant(c1), Operand::Constant(c2)) => {
                                    c1.const_ == c2.const_
                                }
                                _ => o1 == o2,
                            });
                        let aggregates_match = match (agg1, agg2) {
                            (
                                AggregateKind::Adt(d1, v1, a1, _, af1),
                                AggregateKind::Adt(d2, v2, a2, _, af2),
                            ) => d1 == d2 && v1 == v2 && a1 == a2 && af1 == af2,
                            _ => agg1 == agg2,
                        };
                        len_match && operands_pw_match && aggregates_match
                    }
                    (
                        Rvalue::WrapUnsafeBinder(Operand::Constant(c1), ty1),
                        Rvalue::WrapUnsafeBinder(Operand::Constant(c2), ty2),
                    ) => c1.const_ == c2.const_ && ty1 == ty2,

                    _ => s1 == s2,
                }
        }
        _ => s1 == s2,
    }
}
