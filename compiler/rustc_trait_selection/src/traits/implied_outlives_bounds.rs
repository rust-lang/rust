use std::ops::ControlFlow;

use rustc_infer::infer::TypeOutlivesConstraint;
use rustc_infer::infer::canonical::{CanonicalQueryInput, CanonicalQueryResponse};
use rustc_infer::infer::region_constraints::{ConstraintKind, RegionConstraintData};
use rustc_infer::traits::query::OutlivesBound;
use rustc_infer::traits::query::type_op::ImpliedOutlivesBounds;
use rustc_middle::traits::ObligationCause;
use rustc_middle::ty::outlives::{Component, push_outlives_components};
use rustc_middle::ty::{self, ParamEnvAnd, Ty, TyCtxt, TypeVisitable, TypeVisitor, Unnormalized};
use rustc_span::def_id::CRATE_DEF_ID;
use rustc_span::{DUMMY_SP, Span, sym};
use smallvec::{SmallVec, smallvec};

use crate::infer::InferCtxt;
use crate::traits::query::NoSolution;
use crate::traits::query::type_op::QueryTypeOp;
use crate::traits::{ObligationCtxt, wf};

// FIXME(#160491): Remove this once the new implied bounds impl is through FCP.
impl<'tcx> QueryTypeOp<'tcx> for ImpliedOutlivesBounds<'tcx> {
    type QueryResponse = Vec<OutlivesBound<'tcx>>;

    fn try_fast_path(
        _infcx: &InferCtxt<'tcx>,
        key: &ParamEnvAnd<'tcx, Self>,
    ) -> Option<Self::QueryResponse> {
        // Don't go into the query for things that can't possibly have lifetimes.
        match key.value.ty.kind() {
            ty::Tuple(elems) if elems.is_empty() => Some(vec![]),
            ty::Never | ty::Str | ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) => {
                Some(vec![])
            }
            _ => None,
        }
    }

    fn perform_query(
        tcx: TyCtxt<'tcx>,
        canonicalized: CanonicalQueryInput<'tcx, ParamEnvAnd<'tcx, Self>>,
    ) -> Result<CanonicalQueryResponse<'tcx, Self::QueryResponse>, NoSolution> {
        tcx.implied_outlives_bounds((canonicalized, false))
    }
}

pub fn compute_implied_outlives_bounds_inner<'tcx>(
    ocx: &ObligationCtxt<'_, 'tcx>,
    param_env: ty::ParamEnv<'tcx>,
    ty: Ty<'tcx>,
    normalized_ty: Ty<'tcx>,
    span: Span,
) -> Result<Vec<OutlivesBound<'tcx>>, NoSolution> {
    let tcx = ocx.infcx.tcx;
    // Sometimes when we ask what it takes for T: WF, we get back that
    // U: WF is required; in that case, we push U onto this stack and
    // process it next. Because the resulting predicates aren't always
    // guaranteed to be a subset of the original type, so we need to store the
    // WF args we've computed in a set.
    let mut checked_wf_args = rustc_data_structures::fx::FxHashSet::default();
    let mut wf_args = vec![ty.into(), normalized_ty.into()];

    let mut outlives_bounds: Vec<OutlivesBound<'tcx>> = vec![];

    while let Some(arg) = wf_args.pop() {
        if !checked_wf_args.insert(arg) {
            continue;
        }

        let arg = ocx.infcx.deeply_resolve_ignoring_regions(arg);
        // From the full set of obligations, just filter down to the region relationships.
        for obligation in
            wf::unnormalized_obligations(ocx.infcx, param_env, arg, DUMMY_SP, CRATE_DEF_ID)
                .into_flat_iter()
        {
            let pred = ocx
                .deeply_normalize(
                    &ObligationCause::dummy_with_span(span),
                    param_env,
                    Unnormalized::new_wip(obligation.predicate),
                )
                .map_err(|_| NoSolution)?;
            let Some(pred) = pred.kind().no_bound_vars() else {
                continue;
            };
            match pred {
                // FIXME(generic_const_parameter_types): Make sure that `<'a, 'b, const N: &'a &'b u32>`
                // is sound if we ever support that
                ty::PredicateKind::Clause(ty::ClauseKind::Trait(..))
                | ty::PredicateKind::Clause(ty::ClauseKind::HostEffect(..))
                | ty::PredicateKind::Clause(ty::ClauseKind::ConstArgHasType(..))
                | ty::PredicateKind::Subtype(..)
                | ty::PredicateKind::Coerce(..)
                | ty::PredicateKind::Clause(ty::ClauseKind::Projection(..))
                | ty::PredicateKind::DynCompatible(..)
                | ty::PredicateKind::Clause(ty::ClauseKind::ConstEvaluatable(..))
                | ty::PredicateKind::ConstEquate(..)
                | ty::PredicateKind::Ambiguous
                | ty::PredicateKind::SelectAssocCandidate(..)
                | ty::PredicateKind::Clause(ty::ClauseKind::UnstableFeature(_)) => {}

                // We need to search through *all* WellFormed predicates
                ty::PredicateKind::Clause(ty::ClauseKind::WellFormed(term)) => {
                    wf_args.push(term);
                }

                // We need to register region relationships
                ty::PredicateKind::Clause(ty::ClauseKind::RegionOutlives(ty::OutlivesClause(
                    r_a,
                    r_b,
                ))) => outlives_bounds.push(OutlivesBound::RegionSubRegion(r_b, r_a)),

                ty::PredicateKind::Clause(ty::ClauseKind::TypeOutlives(ty::OutlivesClause(
                    ty_a,
                    r_b,
                ))) => {
                    let mut components = smallvec![];
                    push_outlives_components(tcx, ty_a, &mut components);
                    outlives_bounds.extend(implied_bounds_from_components(tcx, r_b, components))
                }
                ty::PredicateKind::Clause(ty::ClauseKind::CompressedTrait(..)) => unreachable!(),
            }
        }
    }

    Ok(outlives_bounds)
}

/// The number of outlives constraints registered in an `InferCtxt` at some point. This allows
/// [`consider_implied_bounds_hack_for_ty`] to only look at the constraints added since then.
#[derive(Clone, Copy, Default)]
pub struct NumRegisteredOutlives {
    type_outlives: usize,
    region_constraints: usize,
}

impl NumRegisteredOutlives {
    pub fn new(infcx: &InferCtxt<'_>) -> Self {
        NumRegisteredOutlives {
            type_outlives: infcx.num_registered_type_outlives_constraints(),
            region_constraints: infcx.with_region_constraints(|data| match data {
                RegionConstraintData::Legacy(legacy_data) => legacy_data.constraints.len(),
                // FIXME(-Zassumptions-on-binders): handle solver data.
                RegionConstraintData::Solver(_solver_data) => 0,
            }),
        }
    }
}

/// If we're at a callsite which should apply the bevy implied bounds hack and
/// `-Zno-implied-bounds-compat` has not been set, then use the registered outlives
/// obligations as implied bounds if we detect `bevy_ecs::*::ParamSet` in the arg.
/// We only consider the obligations registered after computing `since`.
///
/// cc #119956
pub fn consider_implied_bounds_hack_for_ty<'tcx>(
    ocx: &ObligationCtxt<'_, 'tcx>,
    ty: Ty<'tcx>,
    since: NumRegisteredOutlives,
) -> Vec<OutlivesBound<'tcx>> {
    let tcx = ocx.infcx.tcx;
    if !ocx.infcx.tcx.sess.opts.unstable_opts.no_implied_bounds_compat
        && ty.visit_with(&mut ContainsBevyParamSet { tcx }).is_break()
    {
        let mut outlives_bounds = vec![];
        for TypeOutlivesConstraint { sup_type, sub_region, .. } in
            ocx.infcx.registered_type_outlives_constraints_since(since.type_outlives)
        {
            let mut components = smallvec![];
            push_outlives_components(tcx, sup_type, &mut components);
            outlives_bounds.extend(implied_bounds_from_components(tcx, sub_region, components));
        }

        // The new solver already decomposes type outlives goals while evaluating them. This means
        // `&'a u8: 'static` is registered as the region constraint `'a: 'static`, so we have to
        // look at these as well. The old solver never relied on them here.
        if ocx.infcx.next_trait_solver() {
            ocx.infcx.with_region_constraints(|data| {
                // FIXME(-Zassumptions-on-binders): handle solver data.
                let RegionConstraintData::Legacy(data) = data else { return };
                for (constraint, _) in data.constraints.iter().skip(since.region_constraints) {
                    match constraint.kind {
                        ConstraintKind::VarSubVar
                        | ConstraintKind::RegSubVar
                        | ConstraintKind::VarSubReg
                        | ConstraintKind::RegSubReg => outlives_bounds
                            .push(OutlivesBound::RegionSubRegion(constraint.sub, constraint.sup)),
                        // Decomposing type outlives never results in region equalities.
                        ConstraintKind::VarEqVar
                        | ConstraintKind::VarEqReg
                        | ConstraintKind::RegEqReg => {}
                    }
                }
            });
        }
        outlives_bounds
    } else {
        vec![]
    }
}

pub fn query_compute_implied_outlives_bounds<'tcx>(
    ocx: &ObligationCtxt<'_, 'tcx>,
    param_env: ty::ParamEnv<'tcx>,
    ty: Ty<'tcx>,
    disable_implied_bounds_hack: bool,
) -> Result<Vec<OutlivesBound<'tcx>>, NoSolution> {
    // When computing implied bounds by looking at types in the signature,
    // we must be careful to never reveal the hidden types of opaques which
    // the caller can not. That would be unsound as it may give us implied
    // bounds which the caller never actually proves.
    //
    // FIXME(impl_trait_in_assoc_type): We currently do this incorrectly in
    // `fn check_opaque_meets_bounds`, see trait-system-refactor-initiative#159.
    /* if cfg!(debug_assertions) {
        match ocx.infcx.typing_mode_raw() {
            TypingMode::Typeck { defining_opaque_types_and_generators: opaque_types }
            | TypingMode::PostTypeckThroughBorrowck { defining_opaque_types: opaque_types }
            | TypingMode::PostBorrowck { defined_opaque_types: opaque_types } => {
                assert!(opaque_types.is_empty())
            }

            TypingMode::Coherence
            | TypingMode::Reflection
            | TypingMode::PostAnalysis
            | TypingMode::Codegen
            | TypingMode::ErasedNotCoherence(_) => unreachable!(),
        }
    } */

    // FIXME: This doesn't seem right. All call sites already normalize `ty`.
    // We have to normalize in the caller as computing implied bounds from unnormalized
    // types would be unsound. See #100989
    //
    // We must normalize the type so we can compute the right outlives components.
    // for example, if we have some constrained param type like `T: Trait<Out = U>`,
    // and we know that `&'a T::Out` is WF, then we want to imply `U: 'a`.
    let normalized_ty = ocx
        .deeply_normalize(&ObligationCause::dummy(), param_env, Unnormalized::new_wip(ty))
        .map_err(|_| NoSolution)?;

    let mut outlives_bounds =
        compute_implied_outlives_bounds_inner(ocx, param_env, ty, normalized_ty, DUMMY_SP)?;

    if !disable_implied_bounds_hack {
        outlives_bounds.extend(consider_implied_bounds_hack_for_ty(
            ocx,
            ty,
            NumRegisteredOutlives::default(),
        ));
    }

    Ok(outlives_bounds)
}

struct ContainsBevyParamSet<'tcx> {
    tcx: TyCtxt<'tcx>,
}

impl<'tcx> TypeVisitor<TyCtxt<'tcx>> for ContainsBevyParamSet<'tcx> {
    type Result = ControlFlow<()>;

    fn visit_ty(&mut self, t: Ty<'tcx>) -> Self::Result {
        // We only care to match `ParamSet<T>` or `&ParamSet<T>`.
        match t.kind() {
            ty::Adt(def, _) => {
                if self.tcx.item_name(def.did()) == sym::ParamSet
                    && self.tcx.crate_name(def.did().krate) == sym::bevy_ecs
                {
                    return ControlFlow::Break(());
                }
            }
            ty::Ref(_, ty, _) => ty.visit_with(self)?,
            _ => {}
        }

        ControlFlow::Continue(())
    }
}

/// When we have an implied bound that `T: 'a`, we can further break
/// this down to determine what relationships would have to hold for
/// `T: 'a` to hold. We get to assume that the caller has validated
/// those relationships.
fn implied_bounds_from_components<'tcx>(
    tcx: TyCtxt<'tcx>,
    sub_region: ty::Region<'tcx>,
    sup_components: SmallVec<[Component<TyCtxt<'tcx>>; 4]>,
) -> Vec<OutlivesBound<'tcx>> {
    sup_components
        .into_iter()
        .filter_map(|component| {
            match component {
                Component::Region(r) => Some(OutlivesBound::RegionSubRegion(sub_region, r)),
                Component::Param(p) => Some(OutlivesBound::RegionSubParam(sub_region, p)),
                Component::Alias(is_rigid, p) => {
                    // We expect them to be already deeply normalized.
                    debug_assert_eq!(is_rigid, ty::IsRigid::yes_if_next_solver(tcx));
                    Some(OutlivesBound::RegionSubAlias(sub_region, p))
                }
                Component::Placeholder(_p) => {
                    // FIXME(non_lifetime_binders): Placeholders don't currently
                    // imply anything for outlives, though they could easily.
                    None
                }
                Component::EscapingAlias(_) =>
                // If the projection has escaping regions, don't
                // try to infer any implied bounds even for its
                // free components. This is conservative, because
                // the caller will still have to prove that those
                // free components outlive `sub_region`. But the
                // idea is that the WAY that the caller proves
                // that may change in the future and we want to
                // give ourselves room to get smarter here.
                {
                    None
                }
                Component::UnresolvedInferenceVariable(..) => None,
            }
        })
        .collect()
}
