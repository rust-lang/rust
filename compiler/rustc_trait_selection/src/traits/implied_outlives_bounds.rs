use std::ops::ControlFlow;

use rustc_infer::infer::TypeOutlivesConstraint;
use rustc_infer::infer::canonical::{CanonicalQueryInput, CanonicalQueryResponse};
use rustc_infer::traits::query::OutlivesBound;
use rustc_infer::traits::query::type_op::ImpliedOutlivesBounds;
use rustc_middle::traits::ObligationCause;
use rustc_middle::ty::outlives::{Component, push_outlives_components};
use rustc_middle::ty::{
    self, ParamEnvAnd, Ty, TyCtxt, TypeFlags, TypeVisitable, TypeVisitableExt, TypeVisitor,
    Unnormalized,
};
use rustc_span::def_id::CRATE_DEF_ID;
use rustc_span::{DUMMY_SP, Span, sym};
use smallvec::{SmallVec, smallvec};

use crate::infer::InferCtxt;
use crate::traits::query::NoSolution;
use crate::traits::query::type_op::QueryTypeOp;
use crate::traits::{ObligationCtxt, wf};

/// Returns `true` if `ty` is known to have no implied outlives bounds in `param_env`, without
/// having to compute them.
///
/// Implied bounds are the outlives relations between regions and type parameters that follow
/// from `ty` being well-formed. Besides the types that can't possibly have lifetimes, there
/// are none if all of the following hold:
/// - `ty` mentions no regions, no type or const parameters, no placeholders and no inference
///   variables, so there is nothing its well-formedness could relate (at most `'static` to
///   itself, through the where-clauses of an ADT),
/// - `ty` contains no aliases, which could normalize to a type that does mention them, and
/// - there are no where-clauses in scope that normalizing the where-clauses of an ADT could use
///   to bring them in.
///
/// The same is true for a reference to such a type: `&'a T` is well-formed if `T: 'a`, which
/// does not relate `'a` to anything when `T` has no regions or type parameters.
///
/// A type parameter on its own has no implied bounds either, whatever the where-clauses in
/// scope are: nothing is required for it to be well-formed. Neither do tuples, slices, arrays
/// and raw pointers of type parameters and primitive types, which only require their elements
/// to be `Sized`.
pub fn has_trivially_no_implied_bounds<'tcx>(param_env: ty::ParamEnv<'tcx>, ty: Ty<'tcx>) -> bool {
    // Nothing but concrete types: no regions of any kind (`HAS_FREE_LOCAL_NAMES` covers erased
    // ones), no parameters, no inference variables or placeholders, no bound variables and no
    // aliases.
    fn is_closed(ty: Ty<'_>) -> bool {
        !ty.has_type_flags(
            TypeFlags::HAS_FREE_LOCAL_NAMES
                | TypeFlags::HAS_FREE_REGIONS
                | TypeFlags::HAS_BOUND_VARS
                | TypeFlags::HAS_ALIAS,
        )
    }

    // Things that can't possibly have lifetimes, and type parameters.
    fn is_built_from_params_and_primitives(ty: Ty<'_>) -> bool {
        match *ty.kind() {
            ty::Never
            | ty::Str
            | ty::Bool
            | ty::Char
            | ty::Int(_)
            | ty::Uint(_)
            | ty::Float(_)
            | ty::Param(_) => true,
            ty::Tuple(elems) => elems.iter().all(is_built_from_params_and_primitives),
            ty::Slice(elem) | ty::RawPtr(elem, _) => is_built_from_params_and_primitives(elem),
            ty::Array(elem, len) => {
                is_built_from_params_and_primitives(elem)
                    && matches!(len.kind(), ty::ConstKind::Param(_) | ty::ConstKind::Value(_))
            }
            _ => false,
        }
    }

    if is_built_from_params_and_primitives(ty) {
        return true;
    }

    match *ty.kind() {
        ty::Ref(_, pointee, _) => param_env.is_empty() && is_closed(pointee),
        _ => param_env.is_empty() && is_closed(ty),
    }
}

// FIXME(#160491): Remove this once the new implied bounds impl is through FCP.
impl<'tcx> QueryTypeOp<'tcx> for ImpliedOutlivesBounds<'tcx> {
    type QueryResponse = Vec<OutlivesBound<'tcx>>;

    fn try_fast_path(
        _infcx: &InferCtxt<'tcx>,
        key: &ParamEnvAnd<'tcx, Self>,
    ) -> Option<Self::QueryResponse> {
        // Don't go into the query for things that can't possibly have implied bounds.
        has_trivially_no_implied_bounds(key.param_env, key.value.ty).then(Vec::new)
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
    // Nothing to compute for types that can't possibly have implied bounds.
    if has_trivially_no_implied_bounds(param_env, ty)
        && has_trivially_no_implied_bounds(param_env, normalized_ty)
    {
        return Ok(vec![]);
    }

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

/// If we're at a callsite which should apply the bevy implied bounds hack and
/// `-Zno-implied-bounds-compat` has not been set, then use the registered outlives
/// obligations as implied bounds if we detect `bevy_ecs::*::ParamSet` in the arg.
///
/// cc #119956
pub fn consider_implied_bounds_hack_for_ty<'tcx>(
    ocx: &ObligationCtxt<'_, 'tcx>,
    ty: Ty<'tcx>,
    type_outlives_constraints: impl FnOnce() -> Vec<TypeOutlivesConstraint<'tcx>>,
) -> Vec<OutlivesBound<'tcx>> {
    let tcx = ocx.infcx.tcx;
    if !ocx.infcx.tcx.sess.opts.unstable_opts.no_implied_bounds_compat
        && ty.visit_with(&mut ContainsBevyParamSet { tcx }).is_break()
    {
        let mut outlives_bounds = vec![];
        for TypeOutlivesConstraint { sup_type, sub_region, .. } in type_outlives_constraints() {
            let mut components = smallvec![];
            push_outlives_components(tcx, sup_type, &mut components);
            outlives_bounds.extend(implied_bounds_from_components(tcx, sub_region, components));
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
        outlives_bounds.extend(consider_implied_bounds_hack_for_ty(ocx, ty, || {
            ocx.infcx.clone_registered_type_outlives_constraints()
        }));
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
