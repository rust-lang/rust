use rustc_hir::def_id::LocalDefId;
use rustc_middle::query::Providers;
use rustc_middle::ty::TyCtxt;

pub(super) fn provide(providers: &mut Providers) {
    providers.body_is_nounwind = body_is_nounwind;
}

/// Check whether the `optimized_mir` for the given item is known to not unwind.
fn body_is_nounwind(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
    if !tcx.is_mir_available(def_id) {
        return false;
    }

    !tcx.optimized_mir(def_id).can_unwind()
}
