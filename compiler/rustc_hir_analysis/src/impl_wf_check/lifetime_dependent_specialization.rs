use itertools::Itertools as _;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::diagnostics::LifetimeDependentSpecializationFailure;
use rustc_middle::ty::fast_reject::DeepRejectCtxt;
use rustc_middle::ty::trait_def::TraitSpecializationKind;
use rustc_middle::ty::{self, GenericArgs, TyCtxt, Upcast};
use rustc_span::Span;

use super::min_specialization;
use crate::constrained_generic_params::{Parameter, parameters_for};

/// For specialization under the `lifetime_dependent_specialization` feature, we
/// must know all clauses that are specialized on. We add these under `MaySpec`
/// bounds within the parent impl to be decided whenever the parent impl could
/// apply.
///
/// For example, `impl<T: Copy> Trait for Vec<T>` adds `MaySpec(T: Copy)` to
/// `impl<T> Trait for Vec<T>`.
// FIXME(lifetime_dependent_specialization): Consider if we should add `MaySpec`
// bounds to the parent's specializable *items* instead of the impl itself. This
// would mean that we wouldn't need to decide bounds e.g. when calling a method
// that can't be specialized.
pub(crate) fn impl_may_spec_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    parent: LocalDefId,
) -> &'tcx [(ty::Clause<'tcx>, Span)] {
    if !tcx.features().lifetime_dependent_specialization() {
        return &[];
    }
    let trait_id = tcx.impl_trait_id(parent);
    if !tcx.trait_def(trait_id).is_marker
        && let Some(child) = one_potentially_overlapping_impl(
            tcx,
            parent,
            tcx.impl_trait_ref(parent).instantiate_identity().skip_norm_wip(),
        )
        && let Ok(Some(bound)) = tcx.specialization_bound((child.to_def_id(), parent.to_def_id()))
    {
        return tcx.arena.alloc_slice(&[bound]);
    }
    &[]
}

/// We only want one specialized impl for a base impl. This returns that impl if
/// it exists. This just uses a simple deep rejection, which can return `None`
/// when it should return `Some` (see the `impl-pair-disjoint-unification` test).
fn one_potentially_overlapping_impl<'tcx>(
    tcx: TyCtxt<'tcx>,
    parent: LocalDefId,
    parent_ref: ty::TraitRef<'tcx>,
) -> Option<LocalDefId> {
    let reject = DeepRejectCtxt::relate_infer_infer(tcx);
    tcx.local_trait_impls(parent_ref.def_id)
        .iter()
        .copied()
        .filter(|&other| other != parent)
        .filter(|&other| {
            reject.args_may_unify(parent_ref.args, tcx.impl_trait_ref(other).skip_binder().args)
        })
        .exactly_one()
        .ok()
}

/// Return the added bound in the parent's generics, or `None` for minimal specialization.
/// Clause inference tries both directions. Cache failures without reporting them
/// so that `check_specialization` can diagnose just the edge chosen by coherence.
pub(crate) fn specialization_bound<'tcx>(
    tcx: TyCtxt<'tcx>,
    (child, parent): (DefId, DefId),
) -> Result<Option<(ty::Clause<'tcx>, Span)>, LifetimeDependentSpecializationFailure> {
    use LifetimeDependentSpecializationFailure::*;

    // FIXME: `get_impl_args` in `min_specialization` calls `deeply_normalize`. Is that needed here?
    let parent_ref = tcx.impl_trait_ref(parent).instantiate_identity().skip_norm_wip();
    let trait_id = parent_ref.def_id;

    // The parent impl owns the inferred clauses, even when the trait is upstream.
    if !parent.is_local() || !child.is_local() {
        return Err(NonLocalImpl);
    }

    if one_potentially_overlapping_impl(tcx, parent.expect_local(), parent_ref) != child.as_local()
    {
        return Err(WrongImplCount);
    }

    if tcx.trait_def(trait_id).specialization_kind != TraitSpecializationKind::None
        || tcx.impl_trait_header(child).constness != rustc_hir::Constness::NotConst
        || tcx.impl_polarity(child) != ty::ImplPolarity::Positive
    {
        return Err(UnsupportedTraitOrImpl);
    }

    let child_args = renaming(tcx, parent, child, parent_ref)?;

    let parent_clauses = tcx.explicit_clauses_of(parent).instantiate_identity(tcx);
    let child_clauses = tcx.explicit_clauses_of(child).instantiate(tcx, child_args);

    if !parent_clauses.clauses.iter().all(|p| child_clauses.clauses.contains(p)) {
        return Err(MissingParentBound);
    }

    let (bound, span) = child_clauses
        .iter()
        .filter(|(p, _)| !parent_clauses.clauses.contains(p))
        .exactly_one()
        .ok()
        .and_then(|(p, span)| Some((p.skip_norm_wip().as_trait_clause()?, span)))
        .filter(|(p, _)| p.polarity() == ty::ClausePolarity::Positive)
        .ok_or(ExpectedSinglePositiveTraitBound)?;

    let parent_params = parameters_for(tcx, parent_ref, false);
    if parameters_for(tcx, bound, true).iter().any(|param| !parent_params.contains(param)) {
        return Err(UndeterminedBoundParameter);
    }

    if tcx.features().min_specialization()
        && min_specialization::is_always_applicable(
            tcx,
            child.expect_local(),
            parent.expect_local(),
            parent_ref,
            child_clauses,
            parent_clauses,
        )
    {
        return Ok(None);
    }

    let clause = bound.map_bound(|p| ty::ClauseKind::MaySpec(p.trait_ref)).upcast(tcx);
    Ok(Some((clause, span)))
}

/// Rename the child's parameters into the parent's generics, matching the two headers.
fn renaming<'tcx>(
    tcx: TyCtxt<'tcx>,
    parent: DefId,
    child: DefId,
    parent_ref: ty::TraitRef<'tcx>,
) -> Result<GenericArgs<'tcx>, LifetimeDependentSpecializationFailure> {
    use LifetimeDependentSpecializationFailure::*;

    let child_ref = tcx.impl_trait_ref(child);
    let parent_args = GenericArgs::identity_for_item(tcx, parent);

    // We don't care about the order of parameters, so we use the order that they
    // appear in the header. We also need to include any parameters *not* in the
    // header, but we can include those at the end.
    let params = |tr, impl_id: DefId| {
        let declared = tcx.generics_of(impl_id).own_params.iter().map(|p| Parameter(p.index));
        parameters_for(tcx, tr, true).into_iter().chain(declared).unique()
    };
    let child_params = || params(child_ref.instantiate_identity().skip_norm_wip(), child);
    let parent_params = || params(parent_ref, parent);

    let args = tcx.mk_args_from_iter(
        child_params()
            .zip(parent_params())
            .sorted_unstable_by_key(|(c, _)| c.0)
            .map(|(_, p)| parent_args[p.0 as usize]),
    );
    if args.len() != parent_args.len() {
        return Err(DifferentParamCount);
    }
    if !tcx.check_args_compatible(child, args) {
        // Kind of an annoying thing: zip above will use the shorter of the
        // child and parent params. If the child params are longer than the
        // parent params, then the above check passes. We lazily check length
        // again so we don't have `.collect()`, or do other clever things.
        if child_params().count() != parent_params().count() {
            return Err(DifferentParamCount);
        } else {
            return Err(ParamsNotCompatible);
        }
    }
    if child_ref.instantiate(tcx, args).skip_norm_wip() != parent_ref {
        return Err(MismatchedImplHeader);
    }
    Ok(args)
}
