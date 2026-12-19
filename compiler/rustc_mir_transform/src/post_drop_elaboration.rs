use rustc_const_eval::check_consts;
use rustc_middle::mir::*;
use rustc_middle::ty::TyCtxt;

use crate::pass_manager::{MirPass, PassCtx, PassPolicy};

pub(super) struct CheckLiveDrops;

impl<'tcx> MirPass<'tcx> for CheckLiveDrops {
    fn policy(&self, _ctx: &PassCtx<'_>) -> PassPolicy {
        PassPolicy::Required
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        if let Some(err) = check_consts::post_drop_elaboration::check_live_drops(tcx, body) {
            body.tainted_by_errors = body.tainted_by_errors.or(Some(err));
        }
    }

    fn is_mir_dump_enabled(&self) -> bool {
        false
    }
}
