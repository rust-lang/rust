//! # Minimal Specialization
//!
//! This module contains the checks for sound specialization used when the
//! `min_specialization` feature is enabled. This requires that the impl is
//! *always applicable*.
//!
//! If `impl1` specializes `impl2` then `impl1` is always applicable if we know
//! that all the bounds of `impl2` are satisfied, and all of the bounds of
//! `impl1` are satisfied for some choice of lifetimes then we know that
//! `impl1` applies for any choice of lifetimes.
//!
//! ## Basic approach
//!
//! To enforce this requirement on specializations we take the following
//! approach:
//!
//! 1. Match up the args for `impl2` so that the implemented trait and
//!    self-type match those for `impl1`.
//! 2. Check for any direct use of `'static` in the args of `impl2`.
//! 3. Check that all of the generic parameters of `impl1` occur at most once
//!    in the *unconstrained* args for `impl2`. A parameter is constrained if
//!    its value is completely determined by an associated type projection
//!    predicate.
//! 4. Check that all predicates on `impl1` either exist on `impl2` (after
//!    matching args), or are well-formed predicates for the trait's type
//!    arguments.
//!
//! ## Example
//!
//! Suppose we have the following always applicable impl:
//!
//! ```ignore (illustrative)
//! impl<T> SpecExtend<T> for std::vec::IntoIter<T> { /* specialized impl */ }
//! impl<T, I: Iterator<Item=T>> SpecExtend<T> for I { /* default impl */ }
//! ```
//!
//! We get that the generic parameters for `impl2` are `[T, std::vec::IntoIter<T>]`.
//! `T` is constrained to be `<I as Iterator>::Item`, so we check only
//! `std::vec::IntoIter<T>` for repeated parameters, which it doesn't have. The
//! predicates of `impl1` are only `T: Sized`, which is also a predicate of
//! `impl2`. So this specialization is sound.
//!
//! ## Extensions
//!
//! Unfortunately not all specializations in the standard library are allowed
//! by this. So there are two extensions to these rules that allow specializing
//! on some traits: that is, using them as bounds on the specializing impl,
//! even when they don't occur in the base impl.
//!
//! ### rustc_specialization_trait
//!
//! If a trait is always applicable, then it's sound to specialize on it. We
//! check trait is always applicable in the same way as impls, except that step
//! 4 is now "all predicates on `impl1` are always applicable". We require that
//! `specialization` or `min_specialization` is enabled to implement these
//! traits.
//!
//! ### rustc_allow_lifetime_dependent_specialization
//!
//! There are also some specialization on traits with no methods, including the
//! stable `FusedIterator` trait. We allow marking marker traits with an
//! unstable attribute that means we ignore them in point 3 of the checks
//! above. This is unsound, in the sense that the specialized impl may be used
//! when it doesn't apply, but we allow it in the short term since it can't
//! cause use after frees with purely safe code in the same way as specializing
//! on traits with methods can.

use rustc_data_structures::fx::FxHashSet;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_infer::infer::TyCtxtInferExt;
use rustc_infer::traits::specialization_graph::Node;
use rustc_infer::traits::{ObligationCause, TraitErrors};
use rustc_middle::ty::trait_def::TraitSpecializationKind;
use rustc_middle::ty::{self, GenericArg, GenericArgs, TyCtxt, TypeVisitableExt, TypingMode};
use rustc_span::{ErrorGuaranteed, Span};
use rustc_trait_selection::error_reporting::InferCtxtErrorExt;
use rustc_trait_selection::traits::{self, ObligationCtxt, translate_args_with_cause, wf};
use tracing::{debug, instrument};

use crate::diagnostics::GenericArgsOnOverriddenImpl;
use crate::{constrained_generic_params as cgp, diagnostics};

/// Check that `impl1` is a sound specialization
#[instrument(level = "debug", skip(tcx))]
pub(super) fn check_always_applicable(
    tcx: TyCtxt<'_>,
    impl1_def_id: LocalDefId,
    impl2_node: Node,
) -> Result<(), ErrorGuaranteed> {
    let span = tcx.def_span(impl1_def_id);

    let (impl1_trait_ref, impl1_args, impl2_args) = get_impl_args(tcx, impl1_def_id, impl2_node)?;
    let impl2_def_id = impl2_node.def_id();
    debug!(?impl2_def_id, ?impl2_args);

    let parent_args = if impl2_node.is_from_trait() {
        impl2_args.as_slice().to_vec()
    } else {
        unconstrained_parent_impl_args(tcx, impl2_def_id, impl2_args)
    };

    Ok(())
        .and(check_has_items(tcx, impl1_def_id, impl2_node, span))
        .and(check_static_lifetimes(tcx, &parent_args, span))
        .and(check_duplicate_params(tcx, impl1_args, parent_args, span))
        .and(check_predicates(
            tcx,
            impl1_def_id,
            impl1_trait_ref,
            impl1_args,
            impl2_node,
            impl2_args,
        ))
}

fn check_has_items(
    tcx: TyCtxt<'_>,
    impl1_def_id: LocalDefId,
    impl2_node: Node,
    span: Span,
) -> Result<(), ErrorGuaranteed> {
    if let Node::Impl(impl2_id) = impl2_node
        && tcx.associated_item_def_ids(impl1_def_id).is_empty()
    {
        let base_impl_span = tcx.def_span(impl2_id);
        return Err(tcx.dcx().emit_err(diagnostics::EmptySpecialization { span, base_impl_span }));
    }
    Ok(())
}

/// Given a specializing impl `impl1`, and the base impl `impl2`, returns the
/// normalized trait reference of `impl1` and two generic parameters `(S1, S2)`
/// that equate their trait references.
/// The returned types are expressed in terms of the generics of `impl1`.
///
/// Example
///
/// ```ignore (illustrative)
/// impl<A, B> Foo<A> for B { /* impl2 */ }
/// impl<C> Foo<Vec<C>> for C { /* impl1 */ }
/// ```
///
/// Would return `S1 = [C]` and `S2 = [Vec<C>, C]`.
fn get_impl_args(
    tcx: TyCtxt<'_>,
    impl1_def_id: LocalDefId,
    impl2_node: Node,
) -> Result<(ty::TraitRef<'_>, GenericArgs<'_>, GenericArgs<'_>), ErrorGuaranteed> {
    let infcx = &tcx.infer_ctxt().build(TypingMode::non_body_analysis());
    let ocx = ObligationCtxt::new_with_diagnostics(infcx);
    let param_env = tcx.param_env(impl1_def_id);
    let impl1_span = tcx.def_span(impl1_def_id);
    let cause = ObligationCause::misc(impl1_span, impl1_def_id);

    let impl1_trait_ref = ocx
        .deeply_normalize(
            &cause,
            param_env,
            tcx.impl_trait_ref(impl1_def_id).instantiate_identity(),
        )
        .map_err(|errors| infcx.err_ctxt().report_fulfillment_errors(errors))?;

    let impl1_args = GenericArgs::identity_for_item(tcx, impl1_def_id);
    let impl2_args = translate_args_with_cause(
        infcx,
        param_env,
        impl1_def_id.to_def_id(),
        impl1_args,
        impl2_node,
        &cause,
    );

    let errors = ocx.evaluate_obligations_error_on_ambiguity();
    if let TraitErrors::HasErrors(errors) = errors {
        let guar = ocx.infcx.err_ctxt().report_fulfillment_errors(errors);
        return Err(guar);
    }

    let assumed_wf_types = ocx.assumed_wf_types_and_report_errors(param_env, impl1_def_id)?;
    ocx.resolve_regions_and_report_errors(impl1_def_id, param_env, assumed_wf_types)?;
    let Ok((impl1_trait_ref, impl2_args)) =
        infcx.deeply_resolve_via_region_graph((impl1_trait_ref, impl2_args))
    else {
        let span = tcx.def_span(impl1_def_id);
        let guar = tcx.dcx().emit_err(GenericArgsOnOverriddenImpl { span });
        return Err(guar);
    };
    Ok((impl1_trait_ref, impl1_args, impl2_args))
}

/// Returns a list of all of the unconstrained generic parameters of the given impl.
///
/// For example given the impl:
///
/// impl<'a, T, I> ... where &'a I: IntoIterator<Item=&'a T>
///
/// This would return the args corresponding to `['a, I]`, because knowing
/// `'a` and `I` determines the value of `T`.
fn unconstrained_parent_impl_args<'tcx>(
    tcx: TyCtxt<'tcx>,
    impl_def_id: DefId,
    impl_args: GenericArgs<'tcx>,
) -> Vec<GenericArg<'tcx>> {
    let impl_generic_clauses = tcx.clauses_of(impl_def_id);
    let mut unconstrained_parameters = FxHashSet::default();
    let mut constrained_params = FxHashSet::default();
    let impl_trait_ref = tcx.impl_trait_ref(impl_def_id).instantiate_identity().skip_norm_wip();

    // Unfortunately the functions in `constrained_generic_parameters` don't do
    // what we want here. We want only a list of constrained parameters while
    // the functions in `cgp` add the constrained parameters to a list of
    // unconstrained parameters.
    for (clause, _) in impl_generic_clauses.clauses.iter() {
        if let ty::ClauseKind::Projection(proj) = clause.kind().skip_binder() {
            let unbound_trait_ref = proj.projection_term.trait_ref(tcx);
            if unbound_trait_ref == impl_trait_ref {
                continue;
            }

            unconstrained_parameters.extend(cgp::parameters_for(tcx, proj.projection_term, true));

            for param in cgp::parameters_for(tcx, proj.term, false) {
                if !unconstrained_parameters.contains(&param) {
                    constrained_params.insert(param.0);
                }
            }

            unconstrained_parameters.extend(cgp::parameters_for(tcx, proj.term, true));
        }
    }

    impl_args
        .iter()
        .enumerate()
        .filter(|&(idx, _)| !constrained_params.contains(&(idx as u32)))
        .map(|(_, arg)| arg)
        .collect()
}

/// Check that parameters of the derived impl don't occur more than once in the
/// equated args of the base impl.
///
/// For example forbid the following:
///
/// ```ignore (illustrative)
/// impl<A> Tr for A { }
/// impl<B> Tr for (B, B) { }
/// ```
///
/// Note that only consider the unconstrained parameters of the base impl:
///
/// ```ignore (illustrative)
/// impl<S, I: IntoIterator<Item = S>> Tr<S> for I { }
/// impl<T> Tr<T> for Vec<T> { }
/// ```
///
/// The args for the parent impl here are `[T, Vec<T>]`, which repeats `T`,
/// but `S` is constrained in the parent impl, so `parent_args` is only
/// `[Vec<T>]`. This means we allow this impl.
fn check_duplicate_params<'tcx>(
    tcx: TyCtxt<'tcx>,
    impl1_args: GenericArgs<'tcx>,
    parent_args: Vec<GenericArg<'tcx>>,
    span: Span,
) -> Result<(), ErrorGuaranteed> {
    let mut base_params = cgp::parameters_for(tcx, parent_args, true);
    base_params.sort_unstable();
    if let (_, [duplicate, ..]) = base_params.partition_dedup() {
        let param = impl1_args[duplicate.0 as usize];
        return Err(tcx
            .dcx()
            .struct_span_err(span, format!("specializing impl repeats parameter `{param}`"))
            .emit_err());
    }
    Ok(())
}

/// Check that `'static` lifetimes are not introduced by the specializing impl.
///
/// For example forbid the following:
///
/// ```ignore (illustrative)
/// impl<A> Tr for A { }
/// impl Tr for &'static i32 { }
/// ```
fn check_static_lifetimes<'tcx>(
    tcx: TyCtxt<'tcx>,
    parent_args: &Vec<GenericArg<'tcx>>,
    span: Span,
) -> Result<(), ErrorGuaranteed> {
    if tcx.any_free_region_meets(parent_args, |r| r.is_static()) {
        return Err(tcx.dcx().emit_err(diagnostics::StaticSpecialize { span }));
    }
    Ok(())
}

/// Check whether predicates on the specializing impl (`impl1`) are allowed.
///
/// See [`invalid_min_spec_clauses`] for the rules.
#[instrument(level = "debug", skip(tcx))]
fn check_predicates<'tcx>(
    tcx: TyCtxt<'tcx>,
    impl1_def_id: LocalDefId,
    impl1_trait_ref: ty::TraitRef<'tcx>,
    impl1_args: GenericArgs<'tcx>,
    impl2_node: Node,
    impl2_args: GenericArgs<'tcx>,
) -> Result<(), ErrorGuaranteed> {
    let impl1_clauses = tcx.clauses_of(impl1_def_id).instantiate(tcx, impl1_args);
    let impl2_clauses = if impl2_node.is_from_trait() {
        // Always applicable traits have to be always applicable without any assumptions.
        ty::InstantiatedClauses::empty()
    } else {
        tcx.clauses_of(impl2_node.def_id()).instantiate(tcx, impl2_args)
    };
    let wf_clauses =
        impl_wf_clauses(tcx, impl1_def_id, impl1_trait_ref, tcx.param_env(impl1_def_id));
    // We want to report all errors
    let mut res = Ok(());
    for (clause, span) in invalid_min_spec_clauses(tcx, impl1_clauses, impl2_clauses, wf_clauses) {
        let error = match clause.kind().skip_binder() {
            ty::ClauseKind::Trait(trait_clause) => tcx.dcx().span_err(
                span,
                format!("cannot specialize on trait `{}`", tcx.def_path_str(trait_clause.def_id())),
            ),
            ty::ClauseKind::Projection(ty::ProjectionClause { projection_term, term }) => {
                tcx.dcx().span_err(
                    span,
                    format!("cannot specialize on associated type `{projection_term} == {term}`"),
                )
            }
            ty::ClauseKind::MaySpec(..) => tcx
                .dcx()
                .struct_span_err(
                    tcx.def_span(impl1_def_id),
                    format!("impl has child lifetime-dependent specialization"),
                )
                .with_span_label(span, "specialized here")
                .emit_err(),
            _ => tcx.dcx().span_err(span, format!("cannot specialize on predicate `{clause}`")),
        };
        res = res.and(Err(error));
    }
    res
}

/// For a parent/child pair of impls and their clauses, is the child impl always
/// applicable? This is used to "downgrade" potentially lifetime-dependent
/// specialization to always-applicable specialization when possible.
pub(super) fn is_always_applicable<'tcx>(
    tcx: TyCtxt<'tcx>,
    child: LocalDefId,
    parent: LocalDefId,
    parent_ref: ty::TraitRef<'tcx>,
    child_clauses: ty::InstantiatedClauses<'tcx>,
    parent_clauses: ty::InstantiatedClauses<'tcx>,
) -> bool {
    if tcx.associated_item_def_ids(child).is_empty() {
        return false;
    }
    let wf_clauses = impl_wf_clauses(tcx, parent, parent_ref, ty::ParamEnv::empty());
    invalid_min_spec_clauses(tcx, child_clauses, parent_clauses, wf_clauses).next().is_none()
}

/// Predicates required for the impl's trait arguments (including `Self`) to be well-formed.
fn impl_wf_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    impl_id: LocalDefId,
    impl_trait_ref: ty::TraitRef<'tcx>,
    param_env: ty::ParamEnv<'tcx>,
) -> impl Iterator<Item = ty::Clause<'tcx>> {
    let span = tcx.def_span(impl_id);
    impl_trait_ref.args.iter().filter_map(|arg| arg.as_term()).flat_map(move |term| {
        let infcx = &tcx.infer_ctxt().build(TypingMode::non_body_analysis());
        let obligations = wf::obligations(infcx, param_env, impl_id, 0, term, span).unwrap();
        assert!(!obligations.has_infer());
        traits::elaborate(tcx, obligations)
            .filter_map(|obligation| obligation.predicate.as_clause())
    })
}

/// Returns the predicates on the specializing impl (`impl1`) that minimal specialization rejects.
///
/// Each predicate `P` must be one of:
///
/// * Global (not reference any parameters).
/// * A `T: Tr` predicate where `Tr` is an always-applicable trait.
/// * Present on the base impl `impl2`.
/// * A well-formed predicate of a type argument of the trait being implemented,
///   including the `Self`-type.
#[instrument(level = "debug", skip(tcx, wf_clauses))]
fn invalid_min_spec_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    impl1_clauses: ty::InstantiatedClauses<'tcx>,
    impl2_clauses: ty::InstantiatedClauses<'tcx>,
    wf_clauses: impl Iterator<Item = ty::Clause<'tcx>>,
) -> impl Iterator<Item = (ty::Clause<'tcx>, Span)> {
    let impl1_clauses: Vec<(ty::Clause<'_>, _)> =
        traits::elaborate(tcx, impl1_clauses.into_iter().map(|(c, s)| (c.skip_norm_wip(), s)))
            .collect();

    let mut impl2_clauses: Vec<ty::Clause<'_>> =
        traits::elaborate(tcx, impl2_clauses.into_iter().map(|(c, _)| c.skip_norm_wip())).collect();
    debug!(?impl1_clauses, ?impl2_clauses);

    // Since impls of always applicable traits don't get to assume anything, we
    // can also assume their supertraits apply.
    //
    // For example, we allow:
    //
    // #[rustc_specialization_trait]
    // trait AlwaysApplicable: Debug { }
    //
    // impl<T> Tr for T { }
    // impl<T: AlwaysApplicable> Tr for T { }
    //
    // Specializing on `AlwaysApplicable` allows also specializing on `Debug`
    // which is sound because we forbid impls like the following
    //
    // impl<D: Debug> AlwaysApplicable for D { }
    let always_applicable_traits = impl1_clauses
        .iter()
        .copied()
        .filter(|&(clause, _span)| {
            matches!(
                trait_specialization_kind(tcx, clause),
                Some(TraitSpecializationKind::AlwaysApplicable)
            )
        })
        .map(|(c, _span)| c);

    impl2_clauses.extend(wf_clauses);
    impl2_clauses.extend(traits::elaborate(tcx, always_applicable_traits));

    impl1_clauses.into_iter().filter(move |&(clause, _)| {
        !impl2_clauses.contains(&clause) && !can_specialize_on(tcx, clause)
    })
}

#[instrument(level = "debug", skip(tcx))]
fn can_specialize_on<'tcx>(tcx: TyCtxt<'tcx>, clause: ty::Clause<'tcx>) -> bool {
    match clause.kind().skip_binder() {
        // Global predicates are either always true or always false, so we
        // are fine to specialize on.
        _ if clause.is_global() => true,
        // We allow specializing on explicitly marked traits with no associated
        // items.
        ty::ClauseKind::Trait(trait_clause) => {
            matches!(
                tcx.trait_def(trait_clause.def_id()).specialization_kind,
                TraitSpecializationKind::Marker,
            )
        }
        ty::ClauseKind::ConstArgHasType(..) => {
            // FIXME(min_specialization), FIXME(const_generics):
            // It probably isn't right to allow _every_ `ConstArgHasType` but I am somewhat unsure
            // about the actual rules that would be sound. Can't just always error here because otherwise
            // std/core doesn't even compile as they have `const N: usize` in some specializing impls.
            //
            // While we do not support constructs like `<T, const N: T>` there is probably no risk of
            // soundness bugs, but when we support generic const parameter types this will need to be
            // revisited.
            true
        }
        _ => false,
    }
}

fn trait_specialization_kind<'tcx>(
    tcx: TyCtxt<'tcx>,
    clause: ty::Clause<'tcx>,
) -> Option<TraitSpecializationKind> {
    match clause.kind().skip_binder() {
        ty::ClauseKind::Trait(ty::TraitClause { trait_ref, polarity: _ }) => {
            Some(tcx.trait_def(trait_ref.def_id).specialization_kind)
        }
        ty::ClauseKind::RegionOutlives(_)
        | ty::ClauseKind::TypeOutlives(_)
        | ty::ClauseKind::Projection(_)
        | ty::ClauseKind::ConstArgHasType(..)
        | ty::ClauseKind::WellFormed(_)
        | ty::ClauseKind::ConstEvaluatable(..)
        | ty::ClauseKind::MaySpec(_)
        | ty::ClauseKind::UnstableFeature(_)
        | ty::ClauseKind::HostEffect(..) => None,
        ty::ClauseKind::CompressedTrait(..) => unreachable!(),
    }
}
