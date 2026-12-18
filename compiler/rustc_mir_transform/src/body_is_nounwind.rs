use rustc_hir::def_id::LocalDefId;
use rustc_middle::query::Providers;
use rustc_middle::ty::TyCtxt;

pub(super) fn provide(providers: &mut Providers) {
    providers.body_is_nounwind = body_is_nounwind;
}

/// Check whether, based on the `optimized_mir`, a call to the given item is known to not unwind.
/// Note that this determines if the *body* is free of unwinds, if you want to check if a call may
/// unwind, you also need to check `body_determines_unwinding`.
fn body_is_nounwind(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
    // If we don't have MIR for this item, we can't be sure if the body can unwind.
    if !tcx.is_mir_available(def_id) {
        return false;
    }

    !tcx.optimized_mir(def_id).can_unwind()
}
