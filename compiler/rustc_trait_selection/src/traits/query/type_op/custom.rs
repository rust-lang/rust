use std::fmt;

use rustc_errors::ErrorGuaranteed;
use rustc_hir::def_id::LocalDefId;
use rustc_infer::infer::region_constraints::RegionConstraintData;
use rustc_infer::traits::{FromSolverError, ScrubbedTraitError, TraitErrors};
use rustc_middle::traits::query::NoSolution;
use rustc_middle::ty::{TyCtxt, TypeFoldable};
use rustc_span::Span;
use tracing::info;

use crate::infer::InferCtxt;
use crate::infer::canonical::query_response;
use crate::solve::NextSolverError;
use crate::traits::query::type_op::TypeOpOutput;
use crate::traits::{FulfillmentError, ObligationCtxt, OldSolverError};

pub struct CustomTypeOp<F> {
    closure: F,
    description: &'static str,
}

impl<F> CustomTypeOp<F> {
    pub fn new<'tcx, R>(closure: F, description: &'static str) -> Self
    where
        F: FnOnce(&ObligationCtxt<'_, 'tcx>) -> Result<R, NoSolution>,
    {
        CustomTypeOp { closure, description }
    }
}

impl<'tcx, F, R> super::TypeOp<'tcx> for CustomTypeOp<F>
where
    F: FnOnce(&ObligationCtxt<'_, 'tcx>) -> Result<R, NoSolution>,
    R: fmt::Debug + TypeFoldable<TyCtxt<'tcx>>,
{
    type Output = R;
    /// We can't do any custom error reporting for `CustomTypeOp`, so
    /// we can use `!` to enforce that the implementation never provides it.
    type ErrorInfo = !;

    /// Processes the operation and all resulting obligations,
    /// returning the final result along with any region constraints
    /// (they will be given over to the NLL region solver).
    fn fully_perform(
        self,
        infcx: &InferCtxt<'tcx>,
        root_def_id: LocalDefId,
        span: Span,
    ) -> Result<TypeOpOutput<'tcx, Self>, ErrorGuaranteed> {
        if cfg!(debug_assertions) {
            info!("fully_perform({:?})", self);
        }

        Ok(scrape_region_constraints::<_, _, ScrubbedTraitError<'_>>(
            infcx,
            root_def_id,
            self.description,
            span,
            self.closure,
        )?
        .0)
    }
}

impl<F> fmt::Debug for CustomTypeOp<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.description.fmt(f)
    }
}

pub struct FallibleCustomTypeOp<F> {
    closure: F,
    description: &'static str,
}

impl<F> FallibleCustomTypeOp<F> {
    pub fn new<'tcx, R>(closure: F, description: &'static str) -> Self
    where
        F: FnOnce(&ObligationCtxt<'_, 'tcx, FulfillmentError<'tcx>>) -> Result<R, NoSolution>,
    {
        FallibleCustomTypeOp { closure, description }
    }
}

impl<'tcx, F, R> super::TypeOp<'tcx> for FallibleCustomTypeOp<F>
where
    F: FnOnce(&ObligationCtxt<'_, 'tcx, FulfillmentError<'tcx>>) -> Result<R, NoSolution>,
    R: fmt::Debug + TypeFoldable<TyCtxt<'tcx>>,
{
    type Output = R;
    type ErrorInfo = !;

    /// Processes the operation and all resulting obligations,
    /// returning the final result along with any region constraints
    /// (they will be given over to the NLL region solver).
    fn fully_perform(
        self,
        infcx: &InferCtxt<'tcx>,
        root_def_id: LocalDefId,
        span: Span,
    ) -> Result<TypeOpOutput<'tcx, Self>, ErrorGuaranteed> {
        Ok(scrape_region_constraints::<_, _, FulfillmentError<'tcx>>(
            infcx,
            root_def_id,
            self.description,
            span,
            self.closure,
        )?
        .0)
    }
}

impl<F> fmt::Debug for FallibleCustomTypeOp<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.description.fmt(f)
    }
}

/// Executes `op` and then scrapes out all the "old style" region
/// constraints that result, creating query-region-constraints.
pub fn scrape_region_constraints<'tcx, Op, R, E>(
    infcx: &InferCtxt<'tcx>,
    root_def_id: LocalDefId,
    name: &'static str,
    span: Span,
    op: impl FnOnce(&ObligationCtxt<'_, 'tcx, E>) -> Result<R, NoSolution>,
) -> Result<(TypeOpOutput<'tcx, Op>, RegionConstraintData<'tcx>), ErrorGuaranteed>
where
    R: TypeFoldable<TyCtxt<'tcx>>,
    Op: super::TypeOp<'tcx, Output = R>,
    E: FromSolverError<'tcx, NextSolverError<'tcx>> + FromSolverError<'tcx, OldSolverError<'tcx>>,
{
    scrape_region_constraints_lazy_ocx(infcx, root_def_id, name, span, |ocx| {
        op(ocx.insert(ObligationCtxt::new_raw(infcx)))
    })
}

/// Like [`scrape_region_constraints`], but `op` only creates an `ObligationCtxt` if it has
/// obligations to register. If `op` leaves `None` behind, there is nothing left to prove and
/// we don't evaluate an empty fulfillment context.
pub(super) fn scrape_region_constraints_lazy_ocx<'a, 'tcx, Op, R, E>(
    infcx: &'a InferCtxt<'tcx>,
    root_def_id: LocalDefId,
    name: &'static str,
    span: Span,
    op: impl FnOnce(&mut Option<ObligationCtxt<'a, 'tcx, E>>) -> Result<R, NoSolution>,
) -> Result<(TypeOpOutput<'tcx, Op>, RegionConstraintData<'tcx>), ErrorGuaranteed>
where
    R: TypeFoldable<TyCtxt<'tcx>>,
    Op: super::TypeOp<'tcx, Output = R>,
    E: FromSolverError<'tcx, NextSolverError<'tcx>> + FromSolverError<'tcx, OldSolverError<'tcx>>,
{
    // During NLL, we expect that nobody will register region
    // obligations **except** as part of a custom type op (and, at the
    // end of each custom type op, we scrape out the region
    // obligations that resulted). So this vector should be empty on
    // entry.
    let pre_type_outlives = infcx.take_registered_type_outlives_constraints();
    assert!(
        pre_type_outlives.is_empty(),
        "scrape_region_constraints: incoming type outlives = {pre_type_outlives:#?}",
    );
    let pre_assumptions = infcx.take_registered_region_assumptions();
    assert!(
        pre_assumptions.is_empty(),
        "scrape_region_constraints: incoming region assumptions = {pre_assumptions:#?}",
    );

    let value = infcx.commit_if_ok(|_| {
        let mut ocx = None;
        op(&mut ocx)
            .and_then(|v| {
                // Without an `ObligationCtxt` there is nothing left to prove.
                let Some(ocx) = ocx else { return Ok(v) };

                // This is specifically to report non region-dependent errors.
                // Those can happen, for example, for the `Move` trait, which checks
                // trait bounds (not lifetime bounds) in borrowck. In general,
                // this can happen if `prove_fallible_predicate` is used, which
                // invokes `FallableCustomTypeOp`.
                let errors = ocx.evaluate_obligations_error_on_ambiguity();
                match errors {
                    TraitErrors::HasErrors(errors) => {
                        E::try_report_errors(infcx, errors);
                        Err(NoSolution)
                    }
                    TraitErrors::NoErrors => Ok(v),
                }
            })
            .map_err(|NoSolution| {
                // FIXME: In this region-dependent context, `type_op` should only fail due to
                // region-dependent goals. Any other kind of failure indicates a bug and we
                // should ICE.
                //
                // In principle, all non-region errors are expected to be emitted before
                // borrowck. Such errors should taint the body and prevent borrowck from
                // running at all. However, this invariant does not currently hold.
                //
                // Consider:
                //
                // ```ignore (illustrative)
                // struct Foo<T>(T)
                // where
                //     T: Iterator,
                //     <T as Iterator>::Item: Default;
                //
                // fn foo<T>() -> Foo<T> {
                //     loop {}
                // }
                // ```
                //
                // Here, `fn foo` ought to error and taint the body before MIR build, since
                // `Foo<T>` is not well-formed. However, we currently avoid checking this
                // during HIR typeck to prevent duplicate diagnostics.
                //
                // If we ICE here on any non-region-dependent failure, we would trigger ICEs
                // too often for such cases. For now, we emit a delayed bug instead.
                match infcx.tcx.check_potentially_region_dependent_goals(root_def_id) {
                    Ok(_) => infcx
                        .dcx()
                        .span_delayed_bug(span, format!("error performing operation: {name}")),
                    Err(e) => e,
                }
            })
    })?;

    // Next trait solver performs operations locally, and normalize goals should resolve vars.
    let value = infcx.deeply_resolve_ignoring_regions(value);

    let type_outlives_constraints = infcx.take_registered_type_outlives_constraints();
    let region_assumptions = infcx.take_registered_region_assumptions();
    let region_constraint_data = infcx.take_and_reset_region_constraints();
    let region_constraints = query_response::make_query_region_constraints(
        type_outlives_constraints,
        &region_constraint_data,
        region_assumptions,
    );

    if region_constraints.is_empty() {
        Ok((
            TypeOpOutput { output: value, constraints: None, error_info: None },
            region_constraint_data,
        ))
    } else {
        Ok((
            TypeOpOutput {
                output: value,
                constraints: Some(infcx.tcx.arena.alloc(region_constraints)),
                error_info: None,
            },
            region_constraint_data,
        ))
    }
}
