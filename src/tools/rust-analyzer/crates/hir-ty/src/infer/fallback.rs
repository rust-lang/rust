//! Fallback of infer vars to `!` and `i32`/`f64`.

use rustc_hash::{FxBuildHasher, FxHashSet};
use rustc_type_ir::{TyVid, inherent::Ty as _};
use tracing::debug;

use crate::{
    infer::InferenceContext,
    next_solver::{DbInterner, Ty},
};

impl<'db> InferenceContext<'db> {
    pub(super) fn type_inference_fallback(&mut self) {
        debug!(
            "type-inference-fallback start obligations: {:#?}",
            self.table.fulfillment_cx.pending_obligations()
        );

        // All type checking constraints were added, try to fallback unsolved variables.
        self.table.select_obligations_where_possible();

        debug!(
            "type-inference-fallback post selection obligations: {:#?}",
            self.table.fulfillment_cx.pending_obligations()
        );

        let fallback_occurred = self.fallback_types();

        if fallback_occurred {
            // if fallback occurred, previously stalled goals may make progress again
            self.table.select_obligations_where_possible();
        }
    }

    /// Tries to apply a fallback to all unresolved variables.
    ///
    /// - Unconstrained ints are replaced with `i32`.
    ///
    /// - Unconstrained floats are replaced with `f64`
    ///
    /// - Non-numerics are replaced with `!`, if they are diverging.
    ///
    /// Fallback becomes very dubious if we have encountered type-checking errors.
    /// In that case, all variables fallback to Error.
    /// FIXME: ^^^ not implemented.
    ///
    /// Returns `true` if *any* kind of fallback has occurred during this call.
    fn fallback_types(&mut self) -> bool {
        // Check if we have any unresolved variables. If not, no need for fallback.
        let (unresolved_tys, unresolved_ints, unresolved_floats) =
            self.table.infer_ctxt.unresolved_root_variables();

        if unresolved_tys.is_empty() && unresolved_ints.is_empty() && unresolved_floats.is_empty() {
            return false;
        }

        let diverging_fallback = self.calculate_diverging_fallback(&unresolved_tys);

        // We do fallback in two passes, to try to generate
        // better error messages.
        // The first time, we do *not* replace opaque types.
        let mut fallback_occurred = false;

        for vid in unresolved_tys {
            if diverging_fallback.contains(&vid) {
                fallback_occurred = true;
                self.fallback(vid, self.types.types.never, Ty::new_var);
            }
        }

        for ty in unresolved_ints {
            fallback_occurred = true;
            self.fallback(ty, self.types.types.i32, Ty::new_int_var);
        }

        for ty in unresolved_floats {
            // FIXME: rustc sometimes fallbacks to f32
            fallback_occurred = true;
            self.fallback(ty, self.types.types.f64, Ty::new_float_var);
        }

        fallback_occurred
    }

    /// Applies fallback to `fallback` for `vid`.
    fn fallback<V>(
        &mut self,
        vid: V,
        fallback: Ty<'db>,
        vid_to_ty: impl FnOnce(DbInterner<'db>, V) -> Ty<'db>,
    ) {
        let ty = vid_to_ty(self.interner(), vid);
        _ = self.demand_eqtype_fixme_no_diag(ty, fallback);
    }

    fn calculate_diverging_fallback(&self, unresolved_variables: &[TyVid]) -> FxHashSet<TyVid> {
        debug!("calculate_diverging_fallback({:?})", unresolved_variables);

        let unsolved_vids = unresolved_variables.iter();

        // Compute the diverging root vids D -- that is, the root vid of
        // those type variables that (a) are the target of a coercion from
        // a `!` type and (b) have not yet been solved.
        //
        // These variables are the ones that are targets for fallback to
        // either `!` or `()`.
        let diverging_roots: FxHashSet<TyVid> = self
            .table
            .diverging_type_vars
            .iter()
            .map(|&ty| self.shallow_resolve(ty))
            .filter_map(|ty| ty.ty_vid())
            .map(|vid| self.table.infer_ctxt.root_var(vid))
            .collect();
        debug!(
            "calculate_diverging_fallback: diverging_type_vars={:?}",
            self.table.diverging_type_vars
        );
        debug!("calculate_diverging_fallback: diverging_roots={:?}", diverging_roots);

        let mut diverging_vids = vec![];
        for &unsolved_vid in unsolved_vids {
            let root_vid = self.table.infer_ctxt.root_var(unsolved_vid);
            debug!(
                "calculate_diverging_fallback: unsolved_vid={:?} root_vid={:?} diverges={:?}",
                unsolved_vid,
                root_vid,
                diverging_roots.contains(&root_vid),
            );

            if diverging_roots.contains(&root_vid) {
                diverging_vids.push(unsolved_vid);
            }
        }

        let mut diverging_fallback =
            FxHashSet::with_capacity_and_hasher(diverging_vids.len(), FxBuildHasher);

        for &diverging_vid in &diverging_vids {
            diverging_fallback.insert(diverging_vid);
        }

        diverging_fallback
    }
}
