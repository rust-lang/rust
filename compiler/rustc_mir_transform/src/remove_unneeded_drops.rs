//! This pass replaces a drop of a type that does not need dropping, with a goto.
//!
//! When the MIR is built, we check `needs_drop` before emitting a `Drop` for a place. This pass is
//! useful because (unlike MIR building) it runs after type checking, so it can make use of
//! `TypingMode::PostAnalysis` to provide more precise type information, especially about opaque
//! types.

use rustc_middle::mir::*;
use rustc_middle::ty::TyCtxt;
use tracing::{debug, trace};

use super::simplify::simplify_cfg;
use crate::PassPolicy;

/// Removes drop terminators for !needs_drop types.
pub(super) enum RemoveUnneededDrops {
    /// Removes drop terminators before we elaborate drops.
    BeforeElaborateDrops,

    /// Removes drop terminators after inlining.
    AfterInline,
}

impl<'tcx> crate::MirPass<'tcx> for RemoveUnneededDrops {
    fn name(&self) -> &'static str {
        match self {
            Self::BeforeElaborateDrops => "RemoveUnneededDrops-before-elaboratedrops",
            Self::AfterInline => "RemoveUnneededDrops-after-inline",
        }
    }

    fn policy(&self, _ctx: &crate::PassCtx<'_>) -> PassPolicy {
        match self {
            // Required: this contains some of the drop elimination logic that
            // used to be in ElaborateDrops, and keeps the CFG minimal and simple.
            Self::BeforeElaborateDrops => PassPolicy::Required,
            Self::AfterInline => PassPolicy::optional(true),
        }
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        trace!("Running {} on {:?}", self.name(), body.source);

        let typing_env = body.typing_env(tcx);
        let mut should_simplify = false;
        for block in body.basic_blocks.as_mut_preserves_cfg() {
            let terminator = &mut block.terminator;
            let TerminatorKind::Drop { place, target, .. } = terminator.kind else { continue };
            let ty = place.ty(&body.local_decls, tcx).ty;

            if ty.needs_drop(tcx, typing_env) {
                continue;
            }
            debug!("SUCCESS: replacing `drop` with goto({:?})", target);
            terminator.kind = TerminatorKind::goto(target);
            should_simplify = true;
        }

        // if we applied optimizations, we potentially have some cfg to cleanup to
        // make it easier for further passes
        if should_simplify {
            body.basic_blocks.invalidate_cfg_cache();
            simplify_cfg(tcx, body);
        }
    }
}
