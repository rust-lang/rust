use rustc_type_ir::{TypeFoldable, TypeFolder, TypeSuperFoldable, TypeVisitableExt};

use super::{self as ty, Ty, TyCtxt};

struct EraseEscapingFolder<'tcx> {
    tcx: TyCtxt<'tcx>,
}

impl<'tcx> TypeFolder<TyCtxt<'tcx>> for EraseEscapingFolder<'tcx> {
    fn cx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }

    fn fold_ty(&mut self, t: Ty<'tcx>) -> Ty<'tcx> {
        if !t.has_erased() {
            return t;
        }

        match t.kind() {
            ty::Erased(_, layout) => Ty::new_erased(self.tcx, None, layout),
            _ => t.super_fold_with(self),
        }
    }
}

pub fn sanitize_erased_params<'tcx, T: TypeFoldable<TyCtxt<'tcx>>>(tcx: TyCtxt<'tcx>, val: T) -> T {
    val.fold_with(&mut EraseEscapingFolder { tcx })
}
