//! Normalizes MIR in `TypingMode::PostAnalysis` mode, most notably revealing
//! its opaques. We also only normalize specializable associated items once in
//! `PostAnalysis` mode.

use rustc_middle::mir::visit::*;
use rustc_middle::mir::*;
use rustc_middle::ty::{self, Ty, TyCtxt, TypeVisitableExt};
use rustc_span::ErrorGuaranteed;

use crate::PassPolicy;

pub(super) struct PostAnalysisNormalize;

impl<'tcx> crate::MirPass<'tcx> for PostAnalysisNormalize {
    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        let typing_env = body.typing_env(tcx);
        let mut pass = PostAnalysisNormalizeVisitor { tcx, typing_env, tainted_by_errors: None };
        pass.visit_body_preserves_cfg(body);
        if let Some(guar) = pass.tainted_by_errors {
            body.tainted_by_errors = Some(guar);
        }
    }

    fn policy(&self, _ctx: &crate::PassCtx<'_>) -> PassPolicy {
        // Reveals opaque types and normalizes MIR while transitioning to the runtime dialect.
        PassPolicy::Required
    }
}

struct PostAnalysisNormalizeVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
    typing_env: ty::TypingEnv<'tcx>,
    tainted_by_errors: Option<ErrorGuaranteed>,
}

impl<'tcx> MutVisitor<'tcx> for PostAnalysisNormalizeVisitor<'tcx> {
    #[inline]
    fn tcx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }

    #[inline]
    fn visit_place(
        &mut self,
        place: &mut Place<'tcx>,
        _context: PlaceContext,
        _location: Location,
    ) {
        if !self.tcx.next_trait_solver_globally() {
            // `OpaqueCast` projections are only needed if there are opaque types on which projections
            // are performed. After the `PostAnalysisNormalize` pass, all opaque types are replaced with their
            // hidden types, so we don't need these projections anymore.
            //
            // Performance optimization: don't reintern if there is no `OpaqueCast` to remove.
            if place.projection.iter().any(|elem| matches!(elem, ProjectionElem::OpaqueCast(_))) {
                place.projection = self.tcx.mk_place_elems(
                    &place
                        .projection
                        .into_iter()
                        .filter(|elem| !matches!(elem, ProjectionElem::OpaqueCast(_)))
                        .collect::<Vec<_>>(),
                );
            };
        }
        self.super_place(place, _context, _location);
    }

    #[inline]
    fn visit_const_operand(&mut self, constant: &mut ConstOperand<'tcx>, location: Location) {
        // We have to use `try_normalize_erasing_regions` here, since it's
        // possible that we visit impossible-to-satisfy where clauses here,
        // see #91745
        if let Ok(c) = self.tcx.try_normalize_erasing_regions(
            self.typing_env,
            ty::set_aliases_to_non_rigid(self.tcx, constant.const_),
        ) {
            constant.const_ = c;

            if let Err(guar) = c.error_reported() {
                self.tainted_by_errors = Some(guar);
            }
        }
        self.super_const_operand(constant, location);
    }

    #[inline]
    fn visit_ty(&mut self, ty: &mut Ty<'tcx>, _: TyContext) {
        // We have to use `try_normalize_erasing_regions` here, since it's
        // possible that we visit impossible-to-satisfy where clauses here,
        // see #91745
        if let Ok(t) = self.tcx.try_normalize_erasing_regions(
            self.typing_env,
            ty::set_aliases_to_non_rigid(self.tcx, *ty),
        ) {
            *ty = t;

            if let Err(guar) = t.error_reported() {
                self.tainted_by_errors = Some(guar);
            }
        }
    }

    #[inline]
    fn visit_args(&mut self, args: &mut ty::GenericArgs<'tcx>, _: Location) {
        if let Ok(a) = self.tcx.try_normalize_erasing_regions(
            self.typing_env,
            ty::set_aliases_to_non_rigid(self.tcx, *args),
        ) {
            *args = a;

            if let Err(guar) = a.error_reported() {
                self.tainted_by_errors = Some(guar);
            }
        }
    }
}
