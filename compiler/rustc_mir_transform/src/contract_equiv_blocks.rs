//! Contract equivalent basic blocks under the following rules:
//!
//! First, exclude a subset of blocks from contracting. See `fit_for_contracting` below for specifics.
//! Furthermore, GPU target or the presence of any sanitizer means the pass rejects the whole body.
//!
//! Two eligible blocks are then considered to be equivalent if
//! - Their statement kinds match (*).
//! - Their terminator kinds match (*).
//! - The successors must dominate both or neither of the blocks
//! The last rule avoids introducing irreducible control flow.
//! (*) Note that GVN, which runs before this pass, strips spans from Operand::Constant if it can
//! evaluate them. Operand::Constant can be part of several statement kinds and SwitchInt,
//! and carries a span. This comparison is hence span independent for spans that GVN can evaluate.
//!
//! When an equivalence class under the above relation contains more than one block, we replace all
//! but the last block in it by a simple goto jumping to that last block. We chose the last block to
//! avoid jumps to the start block. The blocks are added in the order they appear in the body to the
//! equivalence classes, so the last block in a class with more than one block can never be the
//! start block of the body.

use std::hash::{Hash, Hasher};

use rustc_data_structures::fx::FxHasher;
use rustc_middle::mir::*;
use rustc_middle::ty::TyCtxt;
use smallvec::{SmallVec, smallvec};

use crate::PassPolicy;

pub(super) struct ContractEquivBlocks;

impl<'tcx> crate::MirPass<'tcx> for ContractEquivBlocks {
    fn policy(&self, ctx: &crate::PassCtx<'_>) -> PassPolicy {
        // don't run when debuginfo is enabled. Contracting blocks will invalidate debuginfo, making
        // a debugger show incorrect information.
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

        // collect pairs (hash, block), and sort them. This way we don't need a hash map
        let dominators = body.basic_blocks.dominators();
        let mut blocks_with_hashes: Vec<_> = body
            .basic_blocks
            .iter_enumerated()
            .filter(|&(bb, bb_d)| fit_for_contracting(bb_d) && dominators.is_reachable(bb))
            .map(|(bb, bb_d)| (hash_block(bb_d), bb))
            .collect();

        blocks_with_hashes.sort_unstable();

        let num_contractions_upper_bound: usize =
            blocks_with_hashes.windows(2).filter(|w| w[0].0 == w[1].0).count();

        // The body is left untouched if it has more than 650 blocks and less than 5% of them would
        // disappear.
        // This heuristic avoids invalidating the cfg cache in cases where the number of contractions is
        // not worth it.
        if num_contractions_upper_bound == 0
            || (body.basic_blocks.len() > 650
                && num_contractions_upper_bound * 20 < body.basic_blocks.len())
        {
            return;
        }

        let classes: Vec<EquivalenceClass> = blocks_with_hashes
            .chunk_by(|a, b| a.0 == b.0)
            .filter(|chunk| chunk.len() >= 2)
            .flat_map(|chunk| classes_from_chunk(chunk, body))
            .collect();

        contract_classes(body, &classes);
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

fn classes_from_chunk<'tcx>(
    chunk: &[(u64, BasicBlock)],
    body: &Body<'tcx>,
) -> SmallVec<[EquivalenceClass; 1]> {
    let mut chunk_classes: SmallVec<[EquivalenceClass; 1]> = SmallVec::new();

    'outer: for &(_, bb) in chunk {
        for class in &mut chunk_classes {
            if class.try_push(bb, body) {
                continue 'outer;
            }
        }
        chunk_classes.push(EquivalenceClass::new(bb));
    }

    chunk_classes.retain(|class| class.len() >= 2);
    chunk_classes
}

fn num_blocks_removed(classes: &[EquivalenceClass]) -> usize {
    classes.iter().map(|c| c.len() - 1).sum()
}

fn hash_block<'tcx>(bb_d: &BasicBlockData<'tcx>) -> u64 {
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
    hasher.finish()
}

fn contract_classes<'tcx>(body: &mut Body<'tcx>, classes: &[EquivalenceClass]) {
    // We rejected the body already when the upper bound of contractions did not meet the following
    // heuristic. We check again if the exact check reduced the number of contractions too much.
    if body.basic_blocks.len() > 650 && num_blocks_removed(classes) * 20 < body.basic_blocks.len() {
        return;
    };
    if classes.is_empty() {
        return;
    };
    let blocks = body.basic_blocks.as_mut();
    for class in classes {
        // link all blocks in a class to the last block. Last block, not first, otherwise we
        // might link to the START_BLOCK
        let last_block_i = *class.blocks.last().unwrap(); // Equivalence classes are not empty
        for bb in class.blocks.iter().rev().skip(1) {
            blocks[*bb].statements.clear();
            blocks[*bb].terminator.kind = TerminatorKind::goto(last_block_i);
        }
    }
}

fn fit_for_contracting<'tcx>(bb_d: &BasicBlockData<'tcx>) -> bool {
    // reject cleanup as they are on the cold path anyway and need more invariants
    if bb_d.is_cleanup {
        return false;
    }
    // reject large blocks. They are less likely to be equivalent, and are more expensive to
    // compare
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
    // Exclude calls as they require additional conditions to be checked (`track_caller` for example)
    // Exclude Assert as its panic location comes from a span
    // Exclude Return as there should only be one return block per body anyway
    // Exclude Async Drop and inlineAsm for soundness/caution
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

    if bb1_d.statements.iter().zip(bb2_d.statements.iter()).any(|(s1, s2)| s1.kind != s2.kind) {
        return false;
    }

    let bb1_terminator = &bb1_d.terminator;
    let bb2_terminator = &bb2_d.terminator;

    let terminators_match = bb1_terminator.kind == bb2_terminator.kind;
    if !terminators_match {
        return false;
    }

    let dominators = body.basic_blocks.dominators();

    // Dominator rule: The successors must dominate both or neither of the blocks
    // This prevents irreducible control flow to be introduced by this pass

    // Proof:
    // A CFG is reducible iff every closed walk `W` has an entry: a
    // block of `W` where every path from the start block first meets `W`. That
    // entry dominates `W`. Removing edges preserves this. Each merged block `a`
    // becomes `a -> b`, where `b = blocks.last()` of its class. `a` and `b` share
    // all successors, and only targets `b` gain predecessors. Dominance below is
    // pre-pass. Projection: drop every `b` that is entered through a new edge
    // `a -> b` (so `a -> b -> c` becomes `a -> c`). This maps each post-pass walk
    // to a pre-pass walk on a subset of its blocks.
    //
    // Let `C` be a post-pass closed walk. Its projection `C'` is nonempty, because
    // a kept `a` precedes each dropped `b`. Let `d` be the pre-pass entry of `C'`.
    // Let `P` be a post-pass path that first meets `C` at `x`, with projection
    // `P'`. If `x` is in both `P'` and `C'`, then `x == d`. Otherwise `x` is some
    // target `b`, reached one of two ways: by an original edge with `b` not in
    // `C'`, or by a new edge from some `a` not in `C`. Let `c` follow `b` in `C`.
    // `b -> c` is original, so `c` is in `C'`. Extending `P'` by `b -> c` or
    // `a -> c` gives a pre-pass path that first meets `C'` at `c`. So `c == d`,
    // and `d` does not dominate `b` or `a` respectively. But `d` dominates a
    // member of `b`'s class: `b` if `b` is in `C'`, otherwise its predecessor in
    // `C`, which enters `b` through a new edge. So `d` is a shared successor that
    // dominates some members of the class but not all. The check forbids this:
    // every member passes it against `blocks[0]`, so each shared successor dominates
    // every member or none. Hence every path first meets `C` at `d`, and `C` has an entry.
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
