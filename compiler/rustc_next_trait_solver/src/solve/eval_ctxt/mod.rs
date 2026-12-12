use std::mem;
use std::ops::ControlFlow;

use rustc_type_ir::data_structures::{HashMap, HashSet};
use rustc_type_ir::inherent::*;
use rustc_type_ir::region_constraint::{Assumptions, RegionConstraint};
use rustc_type_ir::relate::Relate;
use rustc_type_ir::relate::solver_relating::RelateExt;
use rustc_type_ir::search_graph::{
    CandidateHeadUsages, LowerAvailableDepth, PathKind, RequiredDepth,
};
use rustc_type_ir::solve::{
    AccessedOpaques, ExternalRegionConstraints, FetchEligibleAssocItemResponse, MaybeInfo,
    NoSolutionOrRerunNonErased, OpaqueTypesJank, QueryResultOrRerunNonErased, RerunCondition,
    RerunNonErased, RerunReason, RerunResultExt, TyOrConstInferVar,
};
use rustc_type_ir::transmute::Answer;
use rustc_type_ir::{
    self as ty, CanonicalQueryInput, ClauseKind, Const, InferCtxtLike, Interner, MayBeErased,
    OpaqueTypeKey, PredicateKind, PredicateProxy, Region, RegionVid, TypeFoldable,
    TypeSuperVisitable, TypeVisitable, TypeVisitableExt, TypeVisitor, TypingMode,
    TypingModeEqWrapper, max_universe,
};
use thin_vec::ThinVec;
use tracing::{Level, debug, instrument, trace, warn};

use super::has_only_region_constraints;
use crate::canonical::{
    canonicalize_goal, canonicalize_response, instantiate_and_apply_query_response,
    response_no_constraints_raw,
};
use crate::coherence;
use crate::delegate::SolverDelegate;
use crate::normalize::{NormalizationFolder, NormalizationWasAmbiguous};
use crate::placeholder::BoundVarReplacer;
use crate::solve::eval_ctxt::fast_path::{
    RerunStalled, compute_goal_fast_path, inlined_rerunning_stalled_goal_may_make_progress,
    rerunning_stalled_goal_may_make_progress,
};
use crate::solve::fast_path::compute_goal_fast_path_cold;
use crate::solve::search_graph::SearchGraph;
use crate::solve::ty::may_use_unstable_feature;
use crate::solve::{
    CanonicalResponse, Certainty, ExternalConstraintsData, FIXPOINT_STEP_LIMIT, Goal,
    GoalEvaluation, GoalSource, GoalStalledOn, GoalStalledOnOpaques, HasChanged, IsIdentity,
    MaybeCause, NestedNormalizationGoals, NoSolution, QueryInput, QueryResult, Response,
    SucceededInErased, VisibleForLeakCheck, inspect,
};

pub mod fast_path;
mod probe;
mod solver_region_constraints;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) enum ForallBinderKind {
    Other,
    CoroutineWitness,
}

impl ForallBinderKind {
    pub(super) fn for_self_ty<I: Interner>(self_ty: I::Ty) -> Self {
        if matches!(self_ty.kind(), ty::CoroutineWitness(..)) {
            Self::CoroutineWitness
        } else {
            Self::Other
        }
    }
}

/// The kind of goal we're currently proving.
///
/// This has effects on cycle handling handling and on how we compute
/// query responses, see the variant descriptions for more info.
#[derive(Debug, Copy, Clone)]
enum CurrentGoalKind {
    Misc,
    /// We're proving an trait goal for a coinductive trait, either an auto trait or `Sized`.
    ///
    /// These are currently the only goals whose impl where-clauses are considered to be
    /// productive steps.
    CoinductiveTrait,
    /// A `ProjectionGoal`. These are temporarily special wrt to cycle handling.
    Projection,
    /// Unlike other goals, `SelectAssocCandidate` goals aren't independent goals but just
    /// implementation details for handling projections of associated terms. When we encounter a
    /// `Projection` goal whose `projection_term` is an associated term, we create a
    /// `SelectAssocCandidate` goal whose expected term is fully unconstrained and evaluate it.
    ///
    /// This would weaken inference however, as the nested goals of select-assoc-candidate never
    /// get the inference constraints from the actual expected term. We just gather candidates from
    /// the select-assoc-candidate goal and return any ambiguous nested goals of it to the caller
    /// (`Projection goal`). The caller handle and evaluate them as if they were its own nested
    /// goals.
    ///
    /// Because of this, evaluating a select-assoc-candidate goal is computing candidates for
    /// projection of an associated term and it never leaks out of the solver.
    SelectAssocCandidate,
}

impl CurrentGoalKind {
    fn from_query_input<I: Interner>(cx: I, input: QueryInput<I, I::Predicate>) -> CurrentGoalKind {
        match input.goal.predicate.kind().skip_binder() {
            ty::PredicateKind::Clause(ty::ClauseKind::Trait(pred)) => {
                if cx.trait_is_coinductive(pred.trait_ref.def_id) {
                    CurrentGoalKind::CoinductiveTrait
                } else {
                    CurrentGoalKind::Misc
                }
            }
            ty::PredicateKind::Clause(ty::ClauseKind::Projection(_)) => CurrentGoalKind::Projection,
            ty::PredicateKind::SelectAssocCandidate(_) => CurrentGoalKind::SelectAssocCandidate,
            _ => CurrentGoalKind::Misc,
        }
    }
}

pub struct EvalCtxt<'a, D, I = <D as SolverDelegate>::Interner>
where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    /// The inference context that backs (mostly) inference and placeholder terms
    /// instantiated while solving goals.
    ///
    /// NOTE: The `InferCtxt` that backs the `EvalCtxt` is intentionally private,
    /// because the `InferCtxt` is much more general than `EvalCtxt`. Methods such
    /// as  `take_registered_type_outlives_constraints` can mess up query responses,
    /// using `At::normalize` is totally wrong, calling `evaluate_root_goal` can
    /// cause coinductive unsoundness, etc.
    ///
    /// Methods that are generally of use for trait solving are *intentionally*
    /// re-declared through the `EvalCtxt` below, often with cleaner signatures
    /// since we don't care about things like `ObligationCause`s and `Span`s here.
    /// If some `InferCtxt` method is missing, please first think defensively about
    /// the method's compatibility with this solver, or if an existing one does
    /// the job already.
    delegate: &'a D,

    /// The variable info for the `var_values`, only used to make an ambiguous response
    /// with no constraints.
    var_kinds: I::CanonicalVarKinds,

    /// What kind of goal we're currently computing, see the enum definition
    /// for more info.
    current_goal_kind: CurrentGoalKind,
    pub(super) var_values: I::GenericArgs,

    /// The highest universe index nameable by the caller.
    ///
    /// When we enter a new binder inside of the query we create new universes
    /// which the caller cannot name. We have to be careful with variables from
    /// these new universes when creating the query response.
    ///
    /// Both because these new universes can prevent us from reaching a fixpoint
    /// if we have a coinductive cycle and because that's the only way we can return
    /// new placeholders to the caller.
    pub(super) max_input_universe: ty::UniverseIndex,
    /// The opaque types from the canonical input. We only need to return opaque types
    /// which have been added to the storage while evaluating this goal.
    pub(super) initial_opaque_types_storage_num_entries:
        <D::Infcx as InferCtxtLike>::OpaqueTypeStorageEntries,

    pub(super) search_graph: &'a mut SearchGraph<D>,

    nested_goals: Vec<(GoalSource, Goal<I, I::Predicate>, Option<GoalStalledOn>)>,

    pub(super) origin_span: I::Span,

    // Has this `EvalCtxt` errored out with `NoSolution` in `try_evaluate_added_goals`?
    //
    // If so, then it can no longer be used to make a canonical query response,
    // since subsequent calls to `try_evaluate_added_goals` have possibly dropped
    // ambiguous goals. Instead, a probe needs to be introduced somewhere in the
    // evaluation code.
    tainted: Result<(), NoSolution>,

    /// Tracks accesses of opaque types while in [`TypingMode::ErasedNotCoherence`].
    pub(super) opaque_accesses: AccessedOpaques,

    pub(super) inspect: inspect::EvaluationStepBuilder<D>,
}

pub trait SolverDelegateEvalExt: SolverDelegate {
    /// Evaluates a goal from **outside** of the trait solver.
    ///
    /// Using this while inside of the solver is wrong as it uses a new
    /// search graph which would break cycle detection.
    fn evaluate_root_goal(
        &self,
        goal: Goal<Self::Interner, <Self::Interner as Interner>::Predicate>,
        span: <Self::Interner as Interner>::Span,
        stalled_on: Option<GoalStalledOn>,
    ) -> Result<GoalEvaluation<Self::Interner>, NoSolution>;

    /// Checks whether a stalled goal would remain stalled if re-evaluated, without consuming
    /// `stalled_on`.
    fn goal_remains_stalled(&self, stalled_on: &GoalStalledOn) -> bool;

    /// Checks whether evaluating `goal` may hold while treating not-yet-defined
    /// opaque types as being kind of rigid.
    ///
    /// See the comment on [OpaqueTypesJank] for more details.
    fn root_goal_may_hold_opaque_types_jank(
        &self,
        goal: Goal<Self::Interner, <Self::Interner as Interner>::Predicate>,
    ) -> bool;

    /// Check whether evaluating `goal` with a depth of `root_depth` may
    /// succeed. This only returns `false` if the goal is guaranteed to
    /// not hold. In case evaluation overflows and fails with ambiguity this
    /// returns `true`.
    ///
    /// This is only intended to be used as a performance optimization
    /// in coherence checking.
    fn root_goal_may_hold_with_depth(
        &self,
        root_depth: usize,
        goal: Goal<Self::Interner, <Self::Interner as Interner>::Predicate>,
    ) -> bool;

    // FIXME: This is only exposed because we need to use it in `analyse.rs`
    // which is not yet uplifted. Once that's done, we should remove this.
    fn evaluate_root_goal_for_proof_tree(
        &self,
        goal: Goal<Self::Interner, <Self::Interner as Interner>::Predicate>,
        span: <Self::Interner as Interner>::Span,
    ) -> (
        Result<NestedNormalizationGoals<Self::Interner>, NoSolution>,
        inspect::GoalEvaluation<Self::Interner>,
    );
}

impl<D, I> SolverDelegateEvalExt for D
where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    #[instrument(level = "debug", skip(self), ret)]
    fn evaluate_root_goal(
        &self,
        goal: Goal<I, I::Predicate>,
        span: I::Span,
        stalled_on: Option<GoalStalledOn>,
    ) -> Result<GoalEvaluation<I>, NoSolution> {
        // Run fast paths *before* building an `EvalCtxt`, saving a little bit of time.
        if let RerunStalled::WontMakeProgress(stalled_maybe_info) =
            rerunning_stalled_goal_may_make_progress(self, stalled_on.as_ref())
        {
            return Ok(GoalEvaluation {
                goal,
                certainty: Certainty::Maybe(stalled_maybe_info),
                has_changed: HasChanged::No,
                stalled_on,
            });
        }

        // No need to try the fast path if stalled_on is `None`, since we already try the fast path
        // immediately when adding new goals. If we didn't check `stalled_on` here we'd be trying
        // the fast path twice for some goals.
        if stalled_on.is_some()
            && let Some(res) = compute_goal_fast_path_cold(self, goal, span)
        {
            return Ok(res);
        }

        let mut result = EvalCtxt::enter_root(self, self.cx().recursion_limit(), span, |ecx| {
            ecx.evaluate_goal_no_fast_paths(GoalSource::Misc, goal)
        });
        maybe_evaluate_root_goal_with_higher_recursion_limit(self, goal, span, &mut result);

        match result {
            Ok(i) => Ok(i),
            Err(NoSolutionOrRerunNonErased::NoSolution(NoSolution)) => Err(NoSolution),
            Err(NoSolutionOrRerunNonErased::RerunNonErased(_)) => {
                unreachable!("this never happens at the root, we're never in erased mode here");
            }
        }
    }

    // This function is very hot and has a single call site.
    #[inline(always)]
    fn goal_remains_stalled(&self, stalled_on: &GoalStalledOn) -> bool {
        match inlined_rerunning_stalled_goal_may_make_progress(self, Some(stalled_on)) {
            RerunStalled::WontMakeProgress(_) => true,
            RerunStalled::MayMakeProgress => false,
        }
    }

    #[instrument(level = "debug", skip(self), ret)]
    fn root_goal_may_hold_opaque_types_jank(
        &self,
        goal: Goal<Self::Interner, <Self::Interner as Interner>::Predicate>,
    ) -> bool {
        self.probe(|| {
            self.evaluate_root_goal(goal, I::Span::dummy(), None).is_ok_and(|r| match r.certainty {
                Certainty::Yes => true,
                Certainty::Maybe(MaybeInfo {
                    cause: _,
                    opaque_types_jank,
                    stalled_on_coroutines: _,
                }) => match opaque_types_jank {
                    OpaqueTypesJank::AllGood => true,
                    OpaqueTypesJank::ErrorIfRigidSelfTy => false,
                },
            })
        })
    }

    fn root_goal_may_hold_with_depth(
        &self,
        root_depth: usize,
        goal: Goal<Self::Interner, <Self::Interner as Interner>::Predicate>,
    ) -> bool {
        self.probe(|| {
            EvalCtxt::enter_root(self, root_depth, I::Span::dummy(), |ecx| {
                ecx.evaluate_goal(GoalSource::Misc, goal, None)
            })
        })
        .is_ok()
    }

    #[instrument(level = "debug", skip(self))]
    fn evaluate_root_goal_for_proof_tree(
        &self,
        goal: Goal<I, I::Predicate>,
        span: I::Span,
    ) -> (Result<NestedNormalizationGoals<I>, NoSolution>, inspect::GoalEvaluation<I>) {
        let mut result =
            evaluate_root_goal_for_proof_tree(self, goal, span, self.cx().recursion_limit());
        maybe_evaluate_root_goal_for_proof_tree_with_higher_recursion_limit(
            self,
            goal,
            span,
            &mut result,
        );
        result
    }
}

/// The old solver doesn't check depth requirement when looking up cache while the next solver
/// does so. Thus the next solver is more prone to overflow. To mitigate breakages, we re-evaluate
/// the overflowed goal with doubled recursion limit and emit a FCW if doing so prevents overflow.
///
/// See the doc comment on `RECURSION_DEPTH_EXCEEDING_LIMIT` and #159228 for more details.
fn maybe_evaluate_root_goal_with_higher_recursion_limit<D, I>(
    delegate: &D,
    goal: Goal<I, I::Predicate>,
    span: I::Span,
    initial_result: &mut Result<GoalEvaluation<I>, NoSolutionOrRerunNonErased>,
) where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    if !delegate.enable_next_solver_overflow_fcw() {
        return;
    }

    let predicate = match initial_result {
        Err(_) => return,
        Ok(goal_evaluation) if !goal_evaluation.certainty.is_overflow() => return,
        Ok(goal_evaluation) => goal_evaluation.goal.predicate,
    };

    let rerun_result = delegate.commit_if_ok(|| {
        let rerun_result =
            EvalCtxt::enter_root(delegate, delegate.cx().recursion_limit() * 2, span, |ecx| {
                ecx.evaluate_goal_no_fast_paths(GoalSource::Misc, goal)
            });

        if rerun_result.as_ref().is_ok_and(|evaluation| evaluation.certainty.is_overflow()) {
            Err(())
        } else {
            Ok(rerun_result)
        }
    });
    if let Ok(rerun_result) = rerun_result {
        delegate.emit_next_solver_overflow_fcw(goal.with(delegate.cx(), predicate), span);
        *initial_result = rerun_result;
    }
}

/// The old solver doesn't check depth requirement when looking up cache while the next solver
/// does so. Thus the next solver is more prone to overflow. To mitigate breakages, we re-evaluate
/// the overflowed goal with doubled recursion limit and emit a FCW if doing so prevents overflow.
///
/// See the doc comment on `RECURSION_DEPTH_EXCEEDING_LIMIT` and #159228 for more details.
fn maybe_evaluate_root_goal_for_proof_tree_with_higher_recursion_limit<D, I>(
    delegate: &D,
    goal: Goal<I, I::Predicate>,
    span: I::Span,
    initial_result: &mut (
        Result<NestedNormalizationGoals<I>, NoSolution>,
        inspect::GoalEvaluation<I>,
    ),
) where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    if !delegate.enable_next_solver_overflow_fcw() {
        return;
    }

    let goal_evaluation = &initial_result.1;
    match goal_evaluation.result {
        Err(_) => return,
        Ok(response) if !response.value.certainty.is_overflow() => return,
        Ok(_) => {}
    }

    let rerun_result = delegate.commit_if_ok(|| {
        let (new_result, new_goal_evaluation) = evaluate_root_goal_for_proof_tree(
            delegate,
            goal,
            span,
            delegate.cx().recursion_limit() * 2,
        );

        if new_goal_evaluation.result.is_ok_and(|response| response.value.certainty.is_overflow()) {
            Err(())
        } else {
            Ok((new_result, new_goal_evaluation))
        }
    });
    if let Ok(rerun_result) = rerun_result {
        let predicate: I::Predicate = goal_evaluation.uncanonicalized_goal.predicate;
        delegate.emit_next_solver_overflow_fcw(goal.with(delegate.cx(), predicate), span);
        *initial_result = rerun_result;
    }
}

impl<'a, D, I> EvalCtxt<'a, D>
where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    pub(super) fn typing_mode(&self) -> TypingMode<I> {
        self.delegate.typing_mode_raw()
    }

    /// Computes the `PathKind` for the step from the current goal to the
    /// nested goal. See #136824 for a more detailed reasoning for this why we care about
    /// the step from a goal to its nested goals.
    ///
    /// For now we're entirely ignoring the reason why the current goal depends on the
    /// nested goal and instead only depend on the current goal itself. This closely
    /// matches the old solver. This is something we'll likely improve as we go forward
    /// afterwards.
    // FIXME(-Znext-solver=coinductive): Nothing interesting going on here right now
    // and we're ignoring the goal source. We should change this going forward.
    pub(super) fn step_kind_to_nested(&self, _source: GoalSource) -> PathKind {
        match self.current_goal_kind {
            // We currently consider a cycle involving a trait goal for a coinductive
            // trait as coinductive as long as it otherwise only includes normalization.
            CurrentGoalKind::CoinductiveTrait => PathKind::Coinductive,
            // We do need to treat cycles involving only coinductive trait goals
            // and normalization as coinductive due to trait-system-refactor-initiative#10.
            CurrentGoalKind::SelectAssocCandidate | CurrentGoalKind::Projection => {
                PathKind::Unknown
            }
            // We probably want to make all traits coinductive in the future,
            // so we treat cycles involving where-clauses of not-yet coinductive
            // traits as ambiguous for now.
            CurrentGoalKind::Misc => PathKind::ForcedAmbiguity,
        }
    }

    /// Creates a root evaluation context and search graph. This should only be
    /// used from outside of any evaluation, and other methods should be preferred
    /// over using this manually (such as [`SolverDelegateEvalExt::evaluate_root_goal`]).
    pub(super) fn enter_root<R>(
        delegate: &D,
        root_depth: usize,
        origin_span: I::Span,
        f: impl FnOnce(&mut EvalCtxt<'_, D>) -> R,
    ) -> R {
        let mut search_graph = SearchGraph::new(root_depth);

        let mut ecx = EvalCtxt {
            delegate,
            search_graph: &mut search_graph,
            nested_goals: Default::default(),
            inspect: inspect::EvaluationStepBuilder::new_noop(),

            // Only relevant when canonicalizing the response,
            // which we don't do within this evaluation context.
            max_input_universe: ty::UniverseIndex::ROOT,
            initial_opaque_types_storage_num_entries: Default::default(),
            var_kinds: Default::default(),
            var_values: Default::default(),
            current_goal_kind: CurrentGoalKind::Misc,
            origin_span,
            tainted: Ok(()),
            opaque_accesses: AccessedOpaques::default(),
        };
        let result = f(&mut ecx);
        assert!(
            ecx.nested_goals.is_empty(),
            "root `EvalCtxt` should not have any goals added to it"
        );
        assert!(!ecx.opaque_accesses.might_rerun());
        assert!(search_graph.is_empty());
        result
    }

    /// Creates a nested evaluation context that shares the same search graph as the
    /// one passed in. This is suitable for evaluation, granted that the search graph
    /// has had the nested goal recorded on its stack. This method only be used by
    /// `search_graph::Delegate::compute_goal`.
    ///
    /// This function takes care of setting up the inference context, setting the anchor,
    /// and registering opaques from the canonicalized input.
    pub(super) fn enter_canonical<T>(
        cx: I,
        search_graph: &'a mut SearchGraph<D>,
        canonical_input: I::CanonicalInput,
        proof_tree_builder: &mut inspect::ProofTreeBuilder<D>,
        f: impl FnOnce(
            &mut EvalCtxt<'_, D>,
            Goal<I, I::Predicate>,
        ) -> Result<T, NoSolutionOrRerunNonErased>,
    ) -> (Result<T, NoSolution>, AccessedOpaques) {
        let (ref delegate, input, var_values) = D::build_with_canonical(cx, &canonical_input);
        let var_values = var_values.var_values;
        for (key, ty) in input.predefined_opaques_in_body.iter() {
            let prev = delegate.register_hidden_type_in_storage(key, ty, I::Span::dummy());
            // It may be possible that two entries in the opaque type storage end up
            // with the same key after resolving contained inference variables.
            //
            // We could put them in the duplicate list but don't have to. The opaques we
            // encounter here are already tracked in the caller, so there's no need to
            // also store them here. We'd take them out when computing the query response
            // and then discard them, as they're already present in the input.
            //
            // Ideally we'd drop duplicate opaque type definitions when computing
            // the canonical input. This is more annoying to implement and may cause a
            // perf regression, so we do it inside of the query for now.
            if let Some(prev) = prev {
                debug!(?key, ?ty, ?prev, "ignore duplicate in `opaque_types_storage`");
            }
        }

        let initial_opaque_types_storage_num_entries = delegate.opaque_types_storage_num_entries();
        if cfg!(debug_assertions) && delegate.typing_mode_raw().is_erased_not_coherence() {
            assert!(delegate.clone_opaque_types_lookup_table().is_empty());
        }

        let mut ecx = EvalCtxt {
            delegate,
            var_kinds: canonical_input.canonical.var_kinds,
            var_values,
            current_goal_kind: CurrentGoalKind::from_query_input(cx, input),
            max_input_universe: canonical_input.canonical.max_universe,
            initial_opaque_types_storage_num_entries,
            search_graph,
            nested_goals: Default::default(),
            origin_span: I::Span::dummy(),
            tainted: Ok(()),
            inspect: proof_tree_builder.new_evaluation_step(var_values),
            opaque_accesses: AccessedOpaques::default(),
        };

        let result = f(&mut ecx, input.goal);
        ecx.inspect.probe_final_state(ecx.delegate, ecx.max_input_universe);
        proof_tree_builder.finish_evaluation_step(ecx.inspect);

        if canonical_input.typing_mode.0.is_erased_not_coherence() {
            debug_assert!(delegate.clone_opaque_types_lookup_table().is_empty());
        }

        // When creating a query response we clone the opaque type constraints
        // instead of taking them. This would cause an ICE here, since we have
        // assertions against dropping an `InferCtxt` without taking opaques.
        // FIXME: Once we remove support for the old impl we can remove this.
        // FIXME: Could we make `build_with_canonical` into `enter_with_canonical` and call this at the end?
        delegate.reset_opaque_types();

        let opaque_accesses = ecx.opaque_accesses;
        (
            match result {
                Ok(i) => Ok(i),
                Err(NoSolutionOrRerunNonErased::NoSolution(NoSolution)) => Err(NoSolution),
                Err(NoSolutionOrRerunNonErased::RerunNonErased(_)) => {
                    // Check that the opaque_accesses state mirrors the result we got.
                    assert!(opaque_accesses.should_bail().is_err());
                    Err(NoSolution)
                }
            },
            opaque_accesses,
        )
    }

    /// Whether two canonical responses are exactly equal except for their
    /// region constraints.
    pub(super) fn responses_equal_modulo_region_constraints(
        &self,
        a: &CanonicalResponse<I>,
        b: &CanonicalResponse<I>,
    ) -> bool {
        if a == b {
            return true;
        }

        // We currently only ever use this function if `a` doesn't have region constraints.
        // This means we only recanonicalize `b`. Could change this if necessary.
        debug_assert!(a.value.external_constraints.region_constraints.is_empty());

        // This is quite ugly. We instantiate the response as if it were a query input
        // and then recanonicalize it without its region constraints.
        //
        // We can't simply compare all other fields of the response here as there can
        // be some inference variables and placeholders created inside of a query which
        // are only mentioned in the region constraints. This then changes the indices
        // of things canonicalized later.
        let cx: I = self.cx();
        let input: CanonicalQueryInput<I, Response<I>> = CanonicalQueryInput {
            canonical: b.clone(),
            typing_mode: TypingModeEqWrapper(self.typing_mode()),
        };
        let (ref delegate, instantiated_response, _) = D::build_with_canonical(cx, &input);
        let Response { certainty, var_values, var_values_is_identity, external_constraints } =
            instantiated_response;
        let ExternalConstraintsData {
            region_constraints: _,
            opaque_types,
            normalization_nested_goals,
        } = &*external_constraints;
        let b_no_regions = canonicalize_response(
            delegate,
            ty::UniverseIndex::ROOT,
            Response {
                certainty,
                var_values,
                var_values_is_identity,
                external_constraints: self.cx().mk_external_constraints(ExternalConstraintsData {
                    region_constraints: match cx.assumptions_on_binders_any() {
                        true => ExternalRegionConstraints::NextGen(RegionConstraint::new_true()),
                        false => ExternalRegionConstraints::Old(vec![]),
                    },
                    opaque_types: opaque_types.clone(),
                    normalization_nested_goals: normalization_nested_goals.clone(),
                }),
            },
        );

        a == &b_no_regions
    }

    pub(super) fn ignore_candidate_head_usages(&mut self, usages: CandidateHeadUsages) {
        self.search_graph.ignore_candidate_head_usages(usages);
    }

    /// Recursively evaluates `goal`, returning whether any inference vars have
    /// been constrained and the certainty of the result.
    fn evaluate_goal(
        &mut self,
        source: GoalSource,
        goal: Goal<I, I::Predicate>,
        stalled_on: Option<GoalStalledOn>,
    ) -> Result<GoalEvaluation<I>, NoSolutionOrRerunNonErased> {
        if let RerunStalled::WontMakeProgress(stalled_maybe_info) =
            rerunning_stalled_goal_may_make_progress(self.delegate, stalled_on.as_ref())
        {
            return Ok(GoalEvaluation {
                goal,
                certainty: Certainty::Maybe(stalled_maybe_info),
                has_changed: HasChanged::No,
                stalled_on,
            });
        }

        // No need to try the fast path if stalled_on is `None`, since we already try the fast path
        // immediately when adding new goals. If we didn't check `stalled_on` here we'd be trying
        // the fast path twice for some goals.
        if stalled_on.is_some()
            && let Some(res) = compute_goal_fast_path_cold(self.delegate, goal, self.origin_span)
        {
            return Ok(res);
        }

        self.evaluate_goal_no_fast_paths(source, goal)
    }

    // Outlining and `#[cold]` matter here because fast paths make it less likely to get here.
    #[cold]
    #[inline(never)]
    fn evaluate_goal_no_fast_paths(
        &mut self,
        source: GoalSource,
        goal: Goal<I, I::Predicate>,
    ) -> Result<GoalEvaluation<I>, NoSolutionOrRerunNonErased> {
        let (normalization_nested_goals, goal_evaluation) = self.evaluate_goal_raw(source, goal)?;
        assert!(normalization_nested_goals.is_empty());
        Ok(goal_evaluation)
    }

    fn evaluate_in_search_graph(
        &mut self,
        canonical_goal: I::CanonicalInput,
        step_kind: PathKind,
    ) -> (Result<CanonicalResponse<I>, NoSolution>, AccessedOpaques) {
        let increase_depth_for_nested =
            match canonical_goal.canonical.value.goal.predicate.kind().skip_binder() {
                // We don't lower the available depth for the `SelectAssocCandidate` goal, as
                // evaluating it is an extra step only exists in the new solver that behaves like a
                // function call rather than an independent nested goal evaluation. So, decreasing
                // the available depth may end up regressions which hit the recursion limits for
                // crates compiled well with the old solver.
                ty::PredicateKind::SelectAssocCandidate(_) => LowerAvailableDepth::No,
                // We also don't lower depth for witness and rigid opaque when proving auto traits.
                // This is to mitigate the overflow FCW warnings in deeply nested async calls.
                // See #159228.
                //
                // We're eventually going to remove the witness type so it's okay to ignore the
                // depth.
                // For rigid opaques, revealing hidden types can be viewed as normalization so it's
                // consistent with the `SelectAssocCandidate` reasoning above.
                ty::PredicateKind::Clause(ty::ClauseKind::Trait(pred)) => {
                    if self.cx().trait_is_auto(pred.trait_ref.def_id) {
                        match pred.self_ty().kind() {
                            ty::CoroutineWitness(..) => LowerAvailableDepth::No,
                            ty::Alias(
                                ty::IsRigid::Yes,
                                ty::AliasTy { kind: ty::Opaque { def_id, .. }, .. },
                            ) => {
                                // We only want to skip lowering depth when the proving is done via
                                // auto trait leakage. If the goal can be proved via item bounds,
                                // we should lower depth faithfully.
                                //
                                // FIXME: We can have param env candidates via TAIT or RTN.
                                // Ideally we'd instead lower the depth for the nested goal instead.
                                // Implementing this is a bit harder.
                                if self
                                    .cx()
                                    .item_self_bounds(def_id.into())
                                    .skip_binder()
                                    .into_iter()
                                    .any(|bound| {
                                        bound
                                            .as_trait_clause()
                                            .is_some_and(|b| b.def_id() == pred.def_id())
                                    })
                                {
                                    LowerAvailableDepth::Yes
                                } else {
                                    LowerAvailableDepth::No
                                }
                            }
                            ty::Bool
                            | ty::Char
                            | ty::Int(..)
                            | ty::Uint(..)
                            | ty::Float(..)
                            | ty::Str
                            | ty::Pat(..)
                            | ty::FnPtr(..)
                            | ty::Array(..)
                            | ty::Slice(..)
                            | ty::RawPtr(..)
                            | ty::Never
                            | ty::Tuple(..)
                            | ty::UnsafeBinder(_)
                            | ty::Param(..)
                            | ty::Placeholder(..)
                            | ty::Bound(..)
                            | ty::Infer(..)
                            | ty::Alias(_, _)
                            | ty::Ref(_, _, _)
                            | ty::Adt(_, _)
                            | ty::Foreign(_)
                            | ty::Dynamic(..)
                            | ty::Error(_)
                            | ty::FnDef(..)
                            | ty::Closure(..)
                            | ty::CoroutineClosure(..)
                            | ty::Coroutine(..) => LowerAvailableDepth::Yes,

                            // FIXME(scrabsha)
                            ty::View(..) => unimplemented!(),
                        }
                    } else {
                        LowerAvailableDepth::Yes
                    }
                }
                ty::PredicateKind::Clause(ty::ClauseKind::HostEffect(_))
                | ty::PredicateKind::Clause(ty::ClauseKind::Projection(_))
                | ty::PredicateKind::Clause(ty::ClauseKind::TypeOutlives(_))
                | ty::PredicateKind::Clause(ty::ClauseKind::RegionOutlives(_))
                | ty::PredicateKind::Clause(ty::ClauseKind::ConstArgHasType(_, _))
                | ty::PredicateKind::Clause(ty::ClauseKind::UnstableFeature(_))
                | ty::PredicateKind::Subtype(_)
                | ty::PredicateKind::Coerce(_)
                | ty::PredicateKind::DynCompatible(_)
                | ty::PredicateKind::Clause(ty::ClauseKind::WellFormed(_))
                | ty::PredicateKind::Clause(ty::ClauseKind::ConstEvaluatable(_))
                | ty::PredicateKind::ConstEquate(_, _)
                | ty::PredicateKind::Ambiguous => LowerAvailableDepth::Yes,
                ty::PredicateKind::Clause(ty::ClauseKind::CompressedTrait(_)) => unreachable!(),
            };
        self.search_graph.evaluate_goal(
            self.cx(),
            canonical_goal,
            step_kind,
            increase_depth_for_nested,
            &mut inspect::ProofTreeBuilder::new_noop(),
        )
    }

    /// Recursively evaluates `goal`, returning the nested goals in case
    /// the nested goal is a `SelectAssocCandidate` goal.
    ///
    /// As all other goal kinds do not return any nested goals and
    /// `SelectAssocCandidate` is only used by `Projection`, all other callsites
    /// should use [`EvalCtxt::evaluate_goal`] which discards that empty
    /// storage.
    pub(super) fn evaluate_goal_raw(
        &mut self,
        source: GoalSource,
        goal: Goal<I, I::Predicate>,
    ) -> Result<(NestedNormalizationGoals<I>, GoalEvaluation<I>), NoSolutionOrRerunNonErased> {
        // We only care about one entry per `OpaqueTypeKey` here,
        // so we only canonicalize the lookup table and ignore
        // duplicate entries.
        let opaque_types = self.delegate.clone_opaque_types_lookup_table();

        let (goal, opaque_types) =
            self.delegate.deeply_resolve_via_unification_table((goal, opaque_types));
        let typing_mode = self.typing_mode();
        let step_kind = self.step_kind_to_nested(source);

        let tracing_span = tracing::span!(
            Level::DEBUG,
            "evaluate_goal_raw in typing mode",
            "{:?} opaques={:?}",
            typing_mode,
            opaque_types
        )
        .entered();

        let (result, orig_values, canonical_goal, succeeded_in_erased) = 'retry_canonicalize: {
            let skip_erased_attempt = match typing_mode {
                TypingMode::Reflection | TypingMode::Coherence => true,
                TypingMode::Typeck { .. }
                | TypingMode::PostTypeckThroughBorrowck { .. }
                | TypingMode::PostBorrowck { .. }
                | TypingMode::Codegen
                | TypingMode::PostAnalysis
                | TypingMode::ErasedNotCoherence(_) => {
                    let mut skip = false;
                    if opaque_types.iter().any(|(_, ty)| ty.is_ty_var())
                        && let PredicateKind::Clause(ClauseKind::Trait(..)) =
                            goal.predicate.kind().skip_binder()
                    {
                        skip = true;
                    }

                    if let PredicateKind::Clause(ClauseKind::Trait(tr)) =
                        goal.predicate.kind().skip_binder()
                        && tr.self_ty().has_coroutines()
                        && self.cx().trait_is_auto(tr.trait_ref.def_id)
                    {
                        // FIXME(#155443): this doesn't make a difference now, but with eager normalization
                        // it likely will.
                        // skip_erased_attempt = true;
                    }

                    skip
                }
            };

            if skip_erased_attempt {
                if typing_mode.is_erased_not_coherence() {
                    match self.opaque_accesses.rerun_always(RerunReason::SkipErasedAttempt)? {}
                } else {
                    debug!("running in original typing mode");
                }
            } else {
                debug!("trying without opaques: {goal:?}");

                let (orig_values, canonical_goal) = canonicalize_goal(
                    self.delegate,
                    goal,
                    &[],
                    TypingMode::ErasedNotCoherence(MayBeErased),
                );

                let (canonical_result, accessed_opaques) =
                    self.evaluate_in_search_graph(canonical_goal, step_kind);

                let should_rerun = should_rerun_after_erased_canonicalization(
                    accessed_opaques,
                    self.typing_mode(),
                    &opaque_types,
                );
                match should_rerun {
                    RerunDecision::Yes => debug!("rerunning in original typing mode"),
                    RerunDecision::No => {
                        break 'retry_canonicalize (
                            canonical_result,
                            orig_values,
                            canonical_goal,
                            SucceededInErased::Yes { accessed_opaques },
                        );
                    }
                    RerunDecision::EagerlyPropagateToParent => {
                        self.opaque_accesses.update(accessed_opaques)?;
                        break 'retry_canonicalize (
                            canonical_result,
                            orig_values,
                            canonical_goal,
                            // If we're propagating up, we should never retry the goal.
                            // That means `No` is fine to return, it doesn't really matter.
                            SucceededInErased::No,
                        );
                    }
                }
            }

            let (orig_values, canonical_goal) =
                canonicalize_goal(self.delegate, goal, &opaque_types, typing_mode);

            let (canonical_result, accessed_opaques) =
                self.evaluate_in_search_graph(canonical_goal, step_kind);
            assert!(
                !accessed_opaques.might_rerun(),
                "we run without TypingMode::ErasedNotCoherence, so opaques are available, and we don't retry if the outer typing mode is ErasedNotCoherence: {accessed_opaques:?} after {goal:?}"
            );

            (canonical_result, orig_values, canonical_goal, SucceededInErased::No)
        };

        debug!(?result);
        let response = match result {
            Ok(response) => {
                debug!("success");
                response
            }
            Err(NoSolution) => {
                debug!("normal failure");
                return Err(NoSolution.into());
            }
        };

        drop(tracing_span);

        let has_changed =
            if !has_only_region_constraints(response) { HasChanged::Yes } else { HasChanged::No };

        let (normalization_nested_goals, certainty) = instantiate_and_apply_query_response(
            self.delegate,
            &orig_values,
            response,
            canonical_goal.canonical.var_kinds,
            self.origin_span,
        );

        // FIXME: We previously had an assert here that checked that recomputing
        // a goal after applying its constraints did not change its response.
        //
        // This assert was removed as it did not hold for goals constraining
        // an inference variable to a recursive alias, e.g. in
        // tests/ui/traits/next-solver/overflow/recursive-self-normalization.rs.
        //
        // Once we have decided on how to handle trait-system-refactor-initiative#75,
        // we should re-add an assert here.

        let stalled_on = match certainty {
            Certainty::Yes => None,
            Certainty::Maybe(maybe_info) => match has_changed {
                // FIXME: We could recompute a *new* set of stalled variables by walking
                // through the orig values, resolving, and computing the root vars of anything
                // that is not resolved. Only when *these* have changed is it meaningful
                // to recompute this goal.
                HasChanged::Yes => None,
                HasChanged::No => Some(self.build_stalled_on(
                    canonical_goal,
                    maybe_info,
                    orig_values,
                    succeeded_in_erased,
                )),
            },
        };

        Ok((
            normalization_nested_goals,
            GoalEvaluation { goal, certainty, has_changed, stalled_on },
        ))
    }

    fn build_stalled_on(
        &self,
        canonical_goal: I::CanonicalInput,
        maybe_info: MaybeInfo,
        stalled_vars: Vec<I::GenericArg>,
        previously_succeeded_in_erased: SucceededInErased,
    ) -> GoalStalledOn {
        // Remove the canonicalized universal vars, since we only care about stalled existentials.
        let mut sub_roots = ThinVec::new();
        let stalled_vars = stalled_vars
            .into_iter()
            .filter_map(|arg| match arg.kind() {
                // Lifetimes can never stall goals.
                ty::GenericArgKind::Lifetime(_) => None,
                ty::GenericArgKind::Type(ty) => match ty.kind() {
                    ty::Infer(ty::TyVar(vid)) => {
                        sub_roots.push(self.delegate.sub_unification_table_root_var(vid));
                        Some(TyOrConstInferVar::Ty(vid))
                    }
                    ty::Infer(ty::IntVar(vid)) => Some(TyOrConstInferVar::TyInt(vid)),
                    ty::Infer(ty::FloatVar(vid)) => Some(TyOrConstInferVar::TyFloat(vid)),
                    ty::Param(_) | ty::Placeholder(_) => None,
                    _ => unreachable!("unexpected orig_value: {ty:?}"),
                },
                ty::GenericArgKind::Const(ct) => match ct.kind() {
                    ty::ConstKind::Infer(ty::InferConst::Var(v)) => {
                        Some(TyOrConstInferVar::Const(v))
                    }
                    ty::ConstKind::Param(_) | ty::ConstKind::Placeholder(_) => None,
                    _ => unreachable!("unexpected orig_value: {ct:?}"),
                },
            })
            .collect();

        GoalStalledOn {
            stalled_vars,
            sub_roots,
            stalled_maybe_info: maybe_info,
            opaques: GoalStalledOnOpaques::Yes {
                num_opaques_in_storage: canonical_goal
                    .canonical
                    .value
                    .predefined_opaques_in_body
                    .len(),
                previously_succeeded_in_erased,
            },
        }
    }

    pub(super) fn compute_goal(
        &mut self,
        goal: Goal<I, I::Predicate>,
    ) -> QueryResultOrRerunNonErased<I> {
        let Goal { param_env, predicate } = goal;
        let kind = predicate.kind();
        self.enter_forall_with_assumptions(kind, param_env, ForallBinderKind::Other, |ecx, kind| {
            Ok(match kind {
                ty::PredicateKind::Clause(ty::ClauseKind::Trait(predicate)) => {
                    ecx.compute_trait_goal(Goal { param_env, predicate }).map(|(r, _via)| r)?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::HostEffect(predicate)) => {
                    ecx.compute_host_effect_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::Projection(predicate)) => {
                    ecx.compute_projection_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::TypeOutlives(predicate)) => {
                    ecx.compute_type_outlives_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::RegionOutlives(predicate)) => {
                    ecx.compute_region_outlives_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::ConstArgHasType(ct, ty)) => {
                    ecx.compute_const_arg_has_type_goal(Goal { param_env, predicate: (ct, ty) })?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::UnstableFeature(symbol)) => {
                    ecx.compute_unstable_feature_goal(param_env, symbol)?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::CompressedTrait(_)) => {
                    unreachable!();
                }
                ty::PredicateKind::Subtype(predicate) => {
                    ecx.compute_subtype_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::Coerce(predicate) => {
                    ecx.compute_coerce_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::DynCompatible(trait_def_id) => {
                    ecx.compute_dyn_compatible_goal(trait_def_id)?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::WellFormed(term)) => {
                    ecx.compute_well_formed_goal(Goal { param_env, predicate: term })?
                }
                ty::PredicateKind::Clause(ty::ClauseKind::ConstEvaluatable(ct)) => {
                    ecx.compute_const_evaluatable_goal(Goal { param_env, predicate: ct })?
                }
                ty::PredicateKind::ConstEquate(_, _) => {
                    panic!("ConstEquate should not be emitted when `-Znext-solver` is active")
                }
                ty::PredicateKind::SelectAssocCandidate(predicate) => {
                    ecx.compute_select_assoc_candidate_goal(Goal { param_env, predicate })?
                }
                ty::PredicateKind::Ambiguous => {
                    ecx.evaluate_added_goals_and_make_canonical_response(Certainty::AMBIGUOUS)?
                }
            })
        })
    }

    // Recursively evaluates all the goals added to this `EvalCtxt` to completion, returning
    // the certainty of all the goals.
    #[instrument(level = "trace", skip(self))]
    pub(super) fn try_evaluate_added_goals(
        &mut self,
    ) -> Result<Certainty, NoSolutionOrRerunNonErased> {
        for _ in 0..FIXPOINT_STEP_LIMIT {
            match self.evaluate_added_goals_step().map_err_to_rerun()? {
                Ok(None) => {}
                Ok(Some(cert)) => return Ok(cert),
                Err(NoSolution) => {
                    self.tainted = Err(NoSolution);
                    return Err(NoSolution.into());
                }
            }
        }

        debug!("try_evaluate_added_goals: encountered overflow");
        Ok(Certainty::overflow(false))
    }

    /// Iterate over all added goals: returning `Ok(Some(_))` in case we can stop rerunning.
    ///
    /// Goals for the next step get directly added to the nested goals of the `EvalCtxt`.
    fn evaluate_added_goals_step(
        &mut self,
    ) -> Result<Option<Certainty>, NoSolutionOrRerunNonErased> {
        // If this loop did not result in any progress, what's our final certainty.
        let mut unchanged_certainty = Some(Certainty::Yes);
        // This mem::take seems super inefficient, given that we push to it again later.
        // Despite that, replacing it has no effect on performance. We tried.
        // (https://github.com/rust-lang/rust/pull/158126)
        for (source, goal, stalled_on) in mem::take(&mut self.nested_goals) {
            // We never handle `SelectAssocCandidate` as a nested goal
            debug_assert!(!matches!(
                goal.predicate.kind().skip_binder(),
                PredicateKind::SelectAssocCandidate(_)
            ));

            let GoalEvaluation { goal, certainty, has_changed, stalled_on } =
                self.evaluate_goal(source, goal, stalled_on)?;
            if has_changed == HasChanged::Yes {
                unchanged_certainty = None;
            }

            match certainty {
                Certainty::Yes => {}
                Certainty::Maybe { .. } => {
                    self.nested_goals.push((source, goal, stalled_on));
                    unchanged_certainty = unchanged_certainty.map(|c| c.and(certainty));
                }
            }
        }

        Ok(unchanged_certainty)
    }

    /// Record impl args in the proof tree for later access by `InspectCandidate`.
    pub(crate) fn record_impl_args(&mut self, impl_args: I::GenericArgs) {
        self.inspect.record_impl_args(self.delegate, self.max_input_universe, impl_args)
    }

    pub(super) fn cx(&self) -> I {
        self.delegate.cx()
    }

    #[instrument(level = "debug", skip(self))]
    pub(super) fn add_goal(
        &mut self,
        source: GoalSource,
        mut goal: Goal<I, I::Predicate>,
    ) -> Result<(), NoSolutionOrRerunNonErased> {
        goal.predicate =
            self.normalize(goal.param_env, ty::Unnormalized::new_wip(goal.predicate))?;
        self.inspect.add_goal(self.delegate, self.max_input_universe, source, goal);

        if let Some(GoalEvaluation { goal, certainty, has_changed: _, stalled_on }) =
            compute_goal_fast_path(self.delegate, goal, self.origin_span)
        {
            match certainty {
                // We're done here
                Certainty::Yes => {}
                Certainty::Maybe(_) => {
                    self.nested_goals.push((source, goal, stalled_on));
                }
            }
        } else {
            self.nested_goals.push((source, goal, None));
        }
        Ok(())
    }

    #[instrument(level = "trace", skip(self, goals))]
    pub(super) fn add_goals(
        &mut self,
        source: GoalSource,
        goals: impl IntoIterator<Item = Goal<I, I::Predicate>>,
    ) -> Result<(), NoSolutionOrRerunNonErased> {
        for goal in goals {
            self.add_goal(source, goal)?;
        }
        Ok(())
    }

    pub(super) fn next_region_var(&mut self) -> Region<I> {
        let region = self.delegate.next_region_infer();
        self.inspect.add_var_value(region);
        region
    }

    pub(super) fn next_ty_infer(&mut self) -> I::Ty {
        let ty = self.delegate.next_ty_infer();
        self.inspect.add_var_value(ty);
        ty
    }

    pub(super) fn next_const_infer(&mut self) -> Const<I> {
        let ct = self.delegate.next_const_infer();
        self.inspect.add_var_value(ct);
        ct
    }

    /// Returns a ty infer or a const infer depending on whether `kind` is a `Ty` or `Const`.
    /// If `kind` is an integer inference variable this will still return a ty infer var.
    pub(super) fn next_term_infer_of_alias_kind(
        &mut self,
        alias_term: ty::AliasTerm<I>,
    ) -> I::Term {
        match alias_term.kind {
            ty::AliasTermKind::ProjectionTy { .. }
            | ty::AliasTermKind::InherentTy { .. }
            | ty::AliasTermKind::OpaqueTy { .. }
            | ty::AliasTermKind::FreeTy { .. } => self.next_ty_infer().into(),
            ty::AliasTermKind::FreeConst { .. }
            | ty::AliasTermKind::InherentConstSelf { .. }
            | ty::AliasTermKind::InherentConstImpl { .. }
            | ty::AliasTermKind::AnonConst { .. }
            | ty::AliasTermKind::ProjectionConst { .. } => self.next_const_infer().into(),
        }
    }

    /// Is the projection predicate is of the form `exists<T> <Ty as Trait>::Assoc = T`.
    ///
    /// This is the case if the `term` does not occur in any other part of the predicate
    /// and is able to name all other placeholder and inference variables.
    #[instrument(level = "trace", skip(self), ret)]
    pub(super) fn term_is_fully_unconstrained(
        &self,
        goal: Goal<I, ty::SelectAssocCandidate<I>>,
    ) -> bool {
        let universe_of_term = match goal.predicate.term.kind() {
            ty::TermKind::Ty(ty) => {
                if let ty::Infer(ty::TyVar(vid)) = ty.kind() {
                    self.delegate.universe_of_ty(vid).unwrap()
                } else {
                    return false;
                }
            }
            ty::TermKind::Const(ct) => {
                if let ty::ConstKind::Infer(ty::InferConst::Var(vid)) = ct.kind() {
                    self.delegate.universe_of_const(vid).unwrap()
                } else {
                    return false;
                }
            }
        };

        struct ContainsTermOrNotNameable<'a, D: SolverDelegate<Interner = I>, I: Interner> {
            term: I::Term,
            universe_of_term: ty::UniverseIndex,
            delegate: &'a D,
            cache: HashSet<I::Ty>,
        }

        impl<D: SolverDelegate<Interner = I>, I: Interner> ContainsTermOrNotNameable<'_, D, I> {
            fn check_nameable(&self, universe: ty::UniverseIndex) -> ControlFlow<()> {
                if self.universe_of_term.can_name(universe) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            }
        }

        impl<D: SolverDelegate<Interner = I>, I: Interner> TypeVisitor<I>
            for ContainsTermOrNotNameable<'_, D, I>
        {
            type Result = ControlFlow<()>;
            fn visit_ty(&mut self, t: I::Ty) -> Self::Result {
                if self.cache.contains(&t) {
                    return ControlFlow::Continue(());
                }

                match t.kind() {
                    ty::Infer(ty::TyVar(vid)) => {
                        if let ty::TermKind::Ty(term) = self.term.kind()
                            && let ty::Infer(ty::TyVar(term_vid)) = term.kind()
                            && self.delegate.root_ty_var(vid) == self.delegate.root_ty_var(term_vid)
                        {
                            return ControlFlow::Break(());
                        }

                        self.check_nameable(self.delegate.universe_of_ty(vid).unwrap())?;
                    }
                    ty::Placeholder(p) => self.check_nameable(p.universe())?,
                    _ => {
                        if t.has_non_region_infer() || t.has_placeholders() {
                            t.super_visit_with(self)?
                        }
                    }
                }

                assert!(self.cache.insert(t));
                ControlFlow::Continue(())
            }

            fn visit_const(&mut self, c: Const<I>) -> Self::Result {
                match c.kind() {
                    ty::ConstKind::Infer(ty::InferConst::Var(vid)) => {
                        if let ty::TermKind::Const(term) = self.term.kind()
                            && let ty::ConstKind::Infer(ty::InferConst::Var(term_vid)) = term.kind()
                            && self.delegate.root_const_var(vid)
                                == self.delegate.root_const_var(term_vid)
                        {
                            return ControlFlow::Break(());
                        }

                        self.check_nameable(self.delegate.universe_of_const(vid).unwrap())
                    }
                    ty::ConstKind::Placeholder(p) => self.check_nameable(p.universe()),
                    _ => {
                        if c.has_non_region_infer() || c.has_placeholders() {
                            c.super_visit_with(self)
                        } else {
                            ControlFlow::Continue(())
                        }
                    }
                }
            }

            fn visit_predicate<P: PredicateProxy<I>>(&mut self, p: P) -> Self::Result {
                if p.has_non_region_infer() || p.has_placeholders() {
                    p.super_visit_with(self)
                } else {
                    ControlFlow::Continue(())
                }
            }

            fn visit_clauses(&mut self, c: I::Clauses) -> Self::Result {
                if c.has_non_region_infer() || c.has_placeholders() {
                    c.super_visit_with(self)
                } else {
                    ControlFlow::Continue(())
                }
            }
        }

        let mut visitor = ContainsTermOrNotNameable {
            delegate: self.delegate,
            universe_of_term,
            term: goal.predicate.term,
            cache: Default::default(),
        };
        goal.predicate.alias.visit_with(&mut visitor).is_continue()
            && goal.param_env.visit_with(&mut visitor).is_continue()
    }

    pub(super) fn sub_unify_ty_vids_raw(&self, a: ty::TyVid, b: ty::TyVid) {
        self.delegate.sub_unify_ty_vids_raw(a, b)
    }

    #[instrument(level = "trace", skip(self, param_env), ret)]
    pub(super) fn eq<T: Relate<I>>(
        &mut self,
        param_env: I::ParamEnv,
        lhs: T,
        rhs: T,
    ) -> Result<(), NoSolutionOrRerunNonErased> {
        self.relate(param_env, lhs, ty::Variance::Invariant, rhs)
    }

    #[instrument(level = "trace", skip(self, param_env), ret)]
    pub(super) fn sub<T: Relate<I>>(
        &mut self,
        param_env: I::ParamEnv,
        sub: T,
        sup: T,
    ) -> Result<(), NoSolutionOrRerunNonErased> {
        self.relate(param_env, sub, ty::Variance::Covariant, sup)
    }

    #[instrument(level = "trace", skip(self, param_env), ret)]
    pub(super) fn relate<T: Relate<I>>(
        &mut self,
        param_env: I::ParamEnv,
        lhs: T,
        variance: ty::Variance,
        rhs: T,
    ) -> Result<(), NoSolutionOrRerunNonErased> {
        let goals = self.delegate.relate(param_env, lhs, variance, rhs, self.origin_span)?;
        for &goal in goals.iter() {
            let source = match goal.predicate.kind().skip_binder() {
                ty::PredicateKind::Clause(ty::ClauseKind::Projection(..)) => {
                    GoalSource::Normalization
                }
                // FIXME(-Znext-solver=coinductive): subtyping goals should
                // likely be unproductive
                ty::PredicateKind::Subtype { .. } => GoalSource::Misc,
                // FIXME(-Znext-solver=coinductive): should these WF goals also be unproductive?
                ty::PredicateKind::Clause(ty::ClauseKind::WellFormed(_)) => GoalSource::Misc,
                p => unreachable!("unexpected nested goal in `relate`: {p:?}"),
            };
            self.add_goal(source, goal)?;
        }
        Ok(())
    }

    /// Equates two values returning the nested goals without adding them
    /// to the nested goals of the `EvalCtxt`.
    ///
    /// If possible, try using `eq` instead which automatically handles nested
    /// goals correctly.
    #[instrument(level = "trace", skip(self, param_env), ret)]
    pub(super) fn eq_and_get_goals<T: Relate<I>>(
        &self,
        param_env: I::ParamEnv,
        lhs: T,
        rhs: T,
    ) -> Result<Vec<Goal<I, I::Predicate>>, NoSolution> {
        Ok(self.delegate.relate(param_env, lhs, ty::Variance::Invariant, rhs, self.origin_span)?)
    }

    pub(super) fn instantiate_binder_with_infer<T: TypeFoldable<I> + Copy>(
        &self,
        value: ty::Binder<I, T>,
    ) -> T {
        self.delegate.instantiate_binder_with_infer(value)
    }

    /// `enter_forall_with_assumptions`, but takes `&mut self` and passes it back through
    /// the callback since it can't be aliased during the call.
    ///
    /// The `param_env` is used to *compute* the assumptions of the binder, not *as* the
    /// assumptions associated with the binder.
    ///
    /// FIXME(inherent_associated_types): fix this?
    pub(super) fn enter_forall_with_assumptions<T: TypeFoldable<I>, U>(
        &mut self,
        value: ty::Binder<I, T>,
        param_env: I::ParamEnv,
        binder_kind: ForallBinderKind,
        f: impl FnOnce(&mut Self, T) -> U,
    ) -> U {
        let prev_u = self.delegate.universe();
        self.delegate.enter_forall_without_assumptions(value, |value| {
            // Invariant: we shouldn't insert empty assumptions if assumptions computation fails.
            // When handling placeholder constraints, we rely on vacancies to force ambiguity.
            let u = self.delegate.universe();
            if u != prev_u {
                // Minimal coroutine mode only computes assumptions for coroutine witness binders;
                // non-coroutine binders get empty assumptions so they propagate constraints to the
                // root without triggering the missing-assumptions ambiguity check.
                if self.cx().assumptions_on_binders_full()
                    || (self.cx().assumptions_on_binders_min_coroutines()
                        && binder_kind == ForallBinderKind::CoroutineWitness)
                {
                    if let Some(assumptions) = self.region_assumptions_for_placeholders_in_universe(
                        value.clone(),
                        u,
                        param_env,
                    ) {
                        self.delegate.insert_placeholder_assumptions(u, assumptions);
                    }
                } else if self.cx().assumptions_on_binders_min_coroutines() {
                    self.delegate.insert_placeholder_assumptions(u, Assumptions::empty());
                }
            }

            f(self, value)
        })
    }

    pub(super) fn deeply_resolve_ignoring_regions<T>(&self, value: T) -> T
    where
        T: TypeFoldable<I>,
    {
        self.delegate.deeply_resolve_ignoring_regions(value)
    }

    pub(super) fn eager_resolve_region(&self, r: Region<I>) -> Region<I> {
        if let ty::ReVar(vid) = r.kind() {
            self.delegate.shallow_resolve_region_var(vid)
        } else {
            r
        }
    }

    pub(super) fn fresh_args_for_item(&mut self, def_id: I::DefId) -> I::GenericArgs {
        let args = self.delegate.fresh_args_for_item(def_id);
        for arg in args.iter() {
            self.inspect.add_var_value(arg);
        }
        args
    }

    pub(super) fn register_solver_region_constraint(
        &self,
        c: RegionConstraint<I>,
        vis: VisibleForLeakCheck,
    ) {
        self.delegate.register_solver_region_constraint(c, vis, self.origin_span);
    }

    pub(super) fn register_ty_outlives(&self, ty: I::Ty, lt: Region<I>) {
        self.delegate.register_ty_outlives(ty, lt, self.origin_span);
    }

    pub(super) fn register_region_outlives(
        &self,
        a: Region<I>,
        b: Region<I>,
        vis: VisibleForLeakCheck,
    ) {
        // `'a: 'b` ==> `'b <= 'a`
        self.delegate.sub_regions(b, a, vis, self.origin_span);
    }

    /// Computes the list of goals required for `arg` to be well-formed
    pub(super) fn well_formed_goals(
        &self,
        param_env: I::ParamEnv,
        term: I::Term,
    ) -> Option<Vec<Goal<I, I::Predicate>>> {
        self.delegate.well_formed_goals(param_env, term)
    }

    pub(super) fn trait_ref_is_knowable(
        &mut self,
        param_env: I::ParamEnv,
        trait_ref: ty::TraitRef<I>,
    ) -> Result<bool, NoSolutionOrRerunNonErased> {
        let delegate = self.delegate;
        let lazily_normalize_ty = |ty| self.structurally_normalize_ty(param_env, ty);
        coherence::trait_ref_is_knowable(&**delegate, trait_ref, lazily_normalize_ty)
            .map(|is_knowable| is_knowable.is_ok())
    }

    pub(super) fn fetch_eligible_assoc_item(
        &self,
        goal_trait_ref: ty::TraitRef<I>,
        trait_assoc_def_id: I::TraitAssocTermId,
        impl_def_id: I::ImplId,
    ) -> FetchEligibleAssocItemResponse<I> {
        self.delegate.fetch_eligible_assoc_item(goal_trait_ref, trait_assoc_def_id, impl_def_id)
    }

    #[instrument(level = "debug", skip(self), ret)]
    pub(super) fn register_hidden_type_in_storage(
        &mut self,
        opaque_type_key: ty::OpaqueTypeKey<I>,
        hidden_ty: I::Ty,
    ) -> Option<I::Ty> {
        self.delegate.register_hidden_type_in_storage(opaque_type_key, hidden_ty, self.origin_span)
    }

    pub(super) fn add_item_bounds_for_hidden_type(
        &mut self,
        opaque_def_id: I::OpaqueTyId,
        opaque_args: I::GenericArgs,
        param_env: I::ParamEnv,
        hidden_ty: I::Ty,
    ) -> Result<(), NoSolutionOrRerunNonErased> {
        let mut goals = Vec::new();
        self.delegate.add_item_bounds_for_hidden_type(
            opaque_def_id,
            opaque_args,
            param_env,
            hidden_ty,
            &mut goals,
        );
        self.add_goals(GoalSource::AliasWellFormed, goals)?;
        Ok(())
    }

    // Try to evaluate a const and normalize the type of the resulting value and make a response.
    pub(super) fn evaluate_const(
        &mut self,
        param_env: I::ParamEnv,
        projection_term: ty::AliasTerm<I>,
        expected_term: I::Term,
        alias_const: ty::AliasConst<I>,
    ) -> QueryResultOrRerunNonErased<I> {
        let alias_const = self.deeply_resolve_ignoring_regions(alias_const);
        let cx = self.cx();

        // FIXME: get rid of this once GCE is removed
        let is_gce = cx.features().generic_const_exprs();

        if self.typing_mode().is_erased_not_coherence()
            && (alias_const.has_opaque_types() || is_gce)
        {
            match self.opaque_accesses.rerun_always(RerunReason::EvaluateConst)? {}
        }

        let evaluated_const = if is_gce {
            self.delegate
                .evaluate_const(param_env, alias_const, |ty| self.normalize(param_env, ty))?
        } else {
            // Postpone evaluation of constants that depend on generic parameters or
            // inference variables.
            //
            // We use `TypingMode::PostAnalysis` here which is not *technically* correct
            // to be revealing opaque types here as borrowcheck has not run yet. However,
            // CTFE itself uses `TypingMode::PostAnalysis` unconditionally even during
            // typeck and not doing so has a lot of (undesirable) fallout (#101478, #119821).
            // As a result we always use a revealed env when resolving the instance to evaluate.
            //
            // FIXME: `const_eval_resolve_for_typeck` should probably just modify the env itself
            // instead of having this logic here
            let evaluation_input = match alias_const.kind {
                // Generic params are allowed in `AnonConstKind::RepeatExprCount` for backcompat
                // reasons as long as evaluation doesn't rely on them to succeed.
                ty::AliasConstKind::Anon { def_id }
                    if matches!(
                        cx.anon_const_kind(def_id.into()),
                        ty::AnonConstKind::RepeatExprCount
                    ) =>
                {
                    if alias_const.has_non_region_infer() {
                        // Diagnostics will sometimes replace the identity args of anon consts in
                        // array repeat expr counts with inference variables so we have to handle this
                        // even though it is not something we should ever actually encounter.
                        //
                        // Array repeat expr counts are allowed to syntactically use generic parameters
                        // but must not actually depend on them in order to evalaute successfully. This means
                        // that it is actually fine to evalaute them in their own environment rather than with
                        // the actually provided generic arguments.
                        cx.delay_bug("AnonConst with infer args but no error reported");
                    }

                    // The generic args of repeat expr counts under `min_const_generics` are not supposed to
                    // affect evaluation of the constant as this would make it a "truly" generic const arg.
                    // To prevent this we discard all the generic arguments and evalaute with identity args
                    // and in its own environment instead of the current environment we are normalizing in.
                    let args = GenericArgs::identity_for_item(cx, def_id.into());
                    let typing_env = TypingEnv::post_analysis_no_rigid_aliases(cx, def_id.into());

                    Ok((typing_env, args))
                }
                _ => {
                    // We are only dealing with "truly" generic/uninferred constants here:
                    // - GCEConsts have been handled separately
                    // - Repeat expr count back compat consts have also been handled separately
                    // So we are free to simply defer evaluation here.
                    //
                    // FIXME: This assumes that `args` are normalized which is not necessarily true
                    //
                    // Const patterns are converted to type system constants before being
                    // evaluated. However, we don't care about them here as pattern evaluation
                    // logic does not go through type system normalization. If it did this would
                    // be a backwards compatibility problem as we do not enforce "syntactic" non-
                    // usage of generic parameters like we do here.
                    if alias_const.args.has_non_region_param()
                        || alias_const.args.has_non_region_placeholders()
                        || alias_const.args.has_non_region_infer()
                    {
                        Err(ty::ConstEvalErr::TooGeneric)
                    } else {
                        // Since there is no generic parameter, we can just drop the environment
                        // to prevent query cycle.
                        let typing_env = TypingEnv::fully_monomorphized();
                        let args = alias_const.args;

                        Ok((typing_env, args))
                    }
                }
            };

            // FIXME: `def_span` will point at the definition of this const; ideally, we'd point at
            // where it gets used as a const generic.
            let span = alias_const.kind.def_span(cx);

            let evaluated = evaluation_input.and_then(|(typing_env, args)| {
                let alias_const = ty::AliasConst::new(cx, alias_const.kind, args);
                let erased_alias_const = cx.erase_and_anonymize_regions(alias_const);
                cx.const_eval_resolve_for_typeck(typing_env, erased_alias_const, span)
            });

            match evaluated {
                Ok(val) => {
                    let ty = self.normalize(param_env, alias_const.type_of(cx))?;
                    Some(Const::new(cx, ty::ConstKind::Value(ValueConst::new(ty, val))))
                }

                Err(ty::ConstEvalErr::Reported(e)) => Some(Const::new_error(cx, e)),
                Err(ty::ConstEvalErr::TooGeneric) => None,
                Err(ty::ConstEvalErr::NonValtreeable(_)) => {
                    cx.delay_bug("Type system constant with non valtree'able type evaluated but no error emitted");
                    None
                }
            }
        };

        match evaluated_const {
            Some(evaluated) => {
                self.eq(param_env, expected_term, evaluated.into())?;
                self.evaluate_added_goals_and_make_canonical_response(Certainty::Yes)
            }
            None if cx.features().gca_const_items() => {
                if alias_const.has_non_region_infer() {
                    self.evaluate_added_goals_and_make_canonical_response(Certainty::AMBIGUOUS)
                } else {
                    // Evaluation failed because the const was too generic or was an invalid type
                    // for const generics. The result of normalization is the alias itself,
                    // unchanged, but marked as rigid.
                    //
                    // We do not instantiate to the `alias_const` passed in, but rather
                    // `projection_term`, which is the unprocessed, original alias contained within
                    // the goal. The `alias_const` passed in might be a Projection whose DefId is an
                    // impl of the trait, however, we want to structurally instantiate to the
                    // original DefId on the trait itself.
                    self.eq(
                        param_env,
                        projection_term.to_term(cx, ty::IsRigid::Yes),
                        expected_term,
                    )?;
                    self.evaluate_added_goals_and_make_canonical_response(Certainty::Yes)
                }
            }
            None => {
                // Legacy behavior: always treat as ambiguous
                self.evaluate_added_goals_and_make_canonical_response(Certainty::AMBIGUOUS)
            }
        }
    }

    pub(super) fn is_transmutable(
        &mut self,
        src: I::Ty,
        dst: I::Ty,
        assume: Const<I>,
    ) -> Result<Answer<Region<I>, I::Ty>, NoSolution> {
        self.delegate.is_transmutable(dst, src, assume)
    }

    pub(super) fn replace_bound_vars<T: TypeFoldable<I>>(
        &self,
        t: T,
        universes: &mut Vec<Option<ty::UniverseIndex>>,
    ) -> T {
        BoundVarReplacer::replace_bound_vars(&**self.delegate, universes, t).0
    }

    pub(super) fn may_use_unstable_feature(
        &mut self,
        param_env: I::ParamEnv,
        symbol: I::Symbol,
    ) -> Result<bool, RerunNonErased> {
        if self.typing_mode().is_erased_not_coherence() {
            match self.opaque_accesses.rerun_always(RerunReason::MayUseUnstableFeature)? {}
        }

        Ok(may_use_unstable_feature(&**self.delegate, param_env, symbol))
    }

    pub(crate) fn opaques_with_sub_unified_hidden_type(
        &self,
        self_ty: I::Ty,
    ) -> Vec<ty::OpaqueAliasTy<I>> {
        if let ty::Infer(ty::TyVar(vid)) = self_ty.kind() {
            self.delegate.opaques_with_sub_unified_hidden_type(vid)
        } else {
            vec![]
        }
    }

    /// To return the constraints of a canonical query to the caller, we canonicalize:
    ///
    /// - `var_values`: a map from bound variables in the canonical goal to
    ///   the values inferred while solving the instantiated goal.
    /// - `external_constraints`: additional constraints which aren't expressible
    ///   using simple unification of inference variables.
    ///
    /// This takes the `shallow_certainty` which represents whether we're confident
    /// that the final result of the current goal only depends on the nested goals.
    ///
    /// In case this is `Certainty::Maybe`, there may still be additional nested goals
    /// or inference constraints required for this candidate to be hold. The candidate
    /// always requires all already added constraints and nested goals.
    #[instrument(level = "trace", skip(self), ret)]
    pub(in crate::solve) fn evaluate_added_goals_and_make_canonical_response(
        &mut self,
        shallow_certainty: Certainty,
    ) -> QueryResultOrRerunNonErased<I> {
        self.inspect.make_canonical_response(shallow_certainty);

        let goals_certainty = self.try_evaluate_added_goals()?;
        assert_eq!(
            self.tainted,
            Ok(()),
            "EvalCtxt is tainted -- nested goals may have been dropped in a \
            previous call to `try_evaluate_added_goals!`"
        );

        let goals_certainty = match self.delegate.cx().assumptions_on_binders_any() {
            true => {
                let certainty = self.eagerly_handle_placeholders()?;
                certainty.and(goals_certainty)
            }
            false => {
                // We only check for leaks from universes which were entered inside
                // of the query.
                self.delegate.leak_check(self.max_input_universe).map_err(|NoSolution| {
                    trace!("failed the leak check");
                    NoSolution
                })?;

                goals_certainty
            }
        };

        let (certainty, normalization_nested_goals) =
            match (self.current_goal_kind, shallow_certainty) {
                // When normalizing, we've replaced the expected term with an unconstrained
                // inference variable. This means that we dropped information which could
                // have been important. We handle this by instead returning the nested goals
                // to the caller, where they are then handled. We only do so if we do not
                // need to recompute the `SelectAssocCandidate` goal afterwards to avoid repeatedly
                // uplifting its nested goals. This is the case if the `shallow_certainty` is
                // `Certainty::Yes`.
                (CurrentGoalKind::SelectAssocCandidate, Certainty::Yes) => {
                    let goals = std::mem::take(&mut self.nested_goals);
                    // As we return all ambiguous nested goals, we can ignore the certainty
                    // returned by `self.try_evaluate_added_goals()`.
                    if goals.is_empty() {
                        assert!(matches!(goals_certainty, Certainty::Yes));
                    }
                    (
                        Certainty::Yes,
                        NestedNormalizationGoals(
                            goals.into_iter().map(|(s, g, _)| (s, g)).collect(),
                        ),
                    )
                }
                _ => {
                    let certainty = shallow_certainty.and(goals_certainty);
                    (certainty, NestedNormalizationGoals::empty())
                }
            };

        if let Certainty::Maybe(
            maybe_info @ MaybeInfo {
                cause: MaybeCause::Overflow { keep_constraints: false, .. },
                opaque_types_jank: _,
                stalled_on_coroutines: _,
            },
        ) = certainty
        {
            // If we have overflow, it's probable that we're substituting a type
            // into itself infinitely and any partial substitutions in the query
            // response are probably not useful anyways, so just return an empty
            // query response.
            //
            // This may prevent us from potentially useful inference, e.g.
            // 2 candidates, one ambiguous and one overflow, which both
            // have the same inference constraints.
            //
            // Changing this to retain some constraints in the future
            // won't be a breaking change, so this is good enough for now.
            return Ok(self.make_ambiguous_response_no_constraints(maybe_info));
        }

        let external_constraints =
            self.compute_external_query_constraints(certainty, normalization_nested_goals);
        let (var_values, mut external_constraints) = self
            .delegate
            .deeply_resolve_via_unification_table((self.var_values, external_constraints));

        // Remove any trivial or duplicated region constraints once we've resolved regions
        let mut unique = HashSet::default();
        if let ExternalRegionConstraints::Old(r) = &mut external_constraints.region_constraints {
            r.retain(|(outlives, _)| !outlives.is_trivial() && unique.insert(*outlives));
        }

        filter_irrelevant_region_constraints(self.delegate, var_values, &mut external_constraints);

        // skip duplicate type outlives constraints with the same region requirements
        // leave constraints we can't compare unchanged
        if let ExternalRegionConstraints::Old(constraints) =
            &mut external_constraints.region_constraints
            && constraints.len() >= 10_000
        {
            let before = constraints.len();

            let mut component_cache: HashMap<I::Ty, Option<Vec<usize>>> = Default::default();

            // use numeric IDs so region sets can be sorted and compared
            let mut region_ids: HashMap<Region<I>, usize> = Default::default();

            let mut signatures = HashSet::default();
            let mut kept = Vec::with_capacity(before);

            for (constraint, vis) in std::mem::take(constraints) {
                if let ty::RegionConstraint::Outlives(ty::OutlivesClause(lhs, rhs)) = constraint
                    && let ty::GenericArgKind::Type(t) = lhs.kind()
                    && matches!(vis, crate::solve::VisibleForLeakCheck::Unreachable)
                    && matches!(rhs.kind(), ty::RePlaceholder(_))
                    && !t.has_infer()
                    && !t.has_escaping_bound_vars()
                {
                    let signature = component_cache.entry(t).or_insert_with(|| {
                        let mut components = Default::default();
                        rustc_type_ir::outlives::push_outlives_components(
                            self.cx(),
                            t,
                            &mut components,
                        );

                        let mut ids = Vec::new();

                        for component in components {
                            match component {
                                rustc_type_ir::outlives::Component::Region(reg) => {
                                    let next_id = region_ids.len();
                                    let id = *region_ids.entry(reg).or_insert(next_id);
                                    ids.push(id);
                                }
                                _ => return None,
                            }
                        }

                        ids.sort_unstable();
                        ids.dedup();

                        (!ids.is_empty()).then_some(ids)
                    });

                    if let Some(signature) = signature {
                        // these constraints are ignored by leak checking
                        // only one needs to be kept
                        if !signatures.insert((rhs, signature.clone())) {
                            continue;
                        }
                    }
                }

                kept.push((constraint, vis));
            }

            *constraints = kept;
        }

        let mut canonical = canonicalize_response(
            self.delegate,
            self.max_input_universe,
            Response {
                certainty,
                var_values,
                var_values_is_identity: IsIdentity::No, // updated below, after canonicalization
                external_constraints: self.cx().mk_external_constraints(external_constraints),
            },
        );
        canonical.value.update_var_values_is_identity();

        Ok(canonical)
    }

    /// Constructs a totally unconstrained, ambiguous response to a goal.
    ///
    /// Take care when using this, since often it's useful to respond with
    /// ambiguity but return constrained variables to guide inference.
    pub(in crate::solve) fn make_ambiguous_response_no_constraints(
        &self,
        maybe: MaybeInfo,
    ) -> CanonicalResponse<I> {
        response_no_constraints_raw(
            self.cx(),
            self.max_input_universe,
            self.var_kinds,
            Certainty::Maybe(maybe),
        )
    }

    /// Computes the region constraints and *new* opaque types registered when
    /// proving a goal.
    ///
    /// If an opaque was already constrained before proving this goal, then the
    /// external constraints do not need to record that opaque, since if it is
    /// further constrained by inference, that will be passed back in the var
    /// values.
    #[instrument(level = "trace", skip(self), ret)]
    fn compute_external_query_constraints(
        &self,
        certainty: Certainty,
        normalization_nested_goals: NestedNormalizationGoals<I>,
    ) -> ExternalConstraintsData<I> {
        // We only return region constraints once the certainty is `Yes`. This
        // is necessary as we may drop nested goals on ambiguity, which may result
        // in unconstrained inference variables in the region constraints. It also
        // prevents us from emitting duplicate region constraints, avoiding some
        // unnecessary work. This slightly weakens the leak check in case it uses
        // region constraints from an ambiguous nested goal. This is tested in both
        // `tests/ui/higher-ranked/leak-check/leak-check-in-selection-5-ambig.rs` and
        // `tests/ui/higher-ranked/leak-check/leak-check-in-selection-6-ambig-unify.rs`.
        let region_constraints = if self.cx().assumptions_on_binders_any() {
            ExternalRegionConstraints::NextGen(if let Certainty::Yes = certainty {
                let constraint = self.delegate.get_solver_region_constraint();
                constraint
            } else {
                RegionConstraint::new_true()
            })
        } else {
            ExternalRegionConstraints::Old(if let Certainty::Yes = certainty {
                self.delegate.make_deduplicated_region_constraints()
            } else {
                vec![]
            })
        };

        // We only return *newly defined* opaque types from canonical queries.
        //
        // Constraints for any existing opaque types are already tracked by changes
        // to the `var_values`.
        let opaque_types = self
            .delegate
            .clone_opaque_types_added_since(self.initial_opaque_types_storage_num_entries);

        if self.typing_mode().is_erased_not_coherence() {
            assert!(opaque_types.is_empty());
        }

        ExternalConstraintsData { region_constraints, opaque_types, normalization_nested_goals }
    }

    pub(super) fn normalize<T: TypeFoldable<I>>(
        &mut self,
        param_env: I::ParamEnv,
        value: ty::Unnormalized<I, T>,
    ) -> Result<T, NoSolutionOrRerunNonErased> {
        let value = self.delegate.deeply_resolve_ignoring_regions(value.skip_normalization());

        if !self.cx().renormalize_rigid_aliases() && !value.has_non_rigid_aliases() {
            return Ok(value);
        }

        // To drop the mutable borrow of self early.
        let infcx = self.delegate.deref();
        let mut folder = NormalizationFolder::new(infcx, vec![], |alias_term| {
            let infer_term = self.next_term_infer_of_alias_kind(alias_term);
            let pred = ty::ProjectionClause { projection_term: alias_term, term: infer_term };
            let goal = Goal::new(self.cx(), param_env, pred);
            let source = GoalSource::Normalization;
            self.inspect.add_goal(self.delegate, self.max_input_universe, source, goal);
            let GoalEvaluation { goal, certainty, has_changed: _, stalled_on } =
                self.evaluate_goal(source, goal, None)?;
            let normalization_was_ambiguous = match certainty {
                Certainty::Yes => NormalizationWasAmbiguous::No,
                Certainty::Maybe(_) => {
                    self.nested_goals.push((source, goal, stalled_on));
                    NormalizationWasAmbiguous::Yes
                }
            };

            Ok((self.deeply_resolve_ignoring_regions(infer_term), normalization_was_ambiguous))
        });
        value.try_fold_with(&mut folder)
    }
}

fn filter_irrelevant_region_constraints<D, I>(
    delegate: &D,
    var_values: I::GenericArgs,
    external_constraints: &mut ExternalConstraintsData<I>,
) where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    #[derive(Default)]
    struct NonTrivialVars {
        vars: HashSet<RegionVid>,
    }
    impl<I> TypeVisitor<I> for NonTrivialVars
    where
        I: Interner,
    {
        type Result = ();
        fn visit_ty(&mut self, t: I::Ty) {
            // If a nested type doesn't have any `ReVar`s, then we won't insert
            // anything into `vars` anyway, so skip for better perf.
            if !t.has_infer_regions() {
                return;
            }
            t.super_visit_with(self);
        }
        fn visit_const(&mut self, c: Const<I>) {
            // The same goes for consts.
            if !c.has_infer_regions() {
                return;
            }
            c.super_visit_with(self);
        }
        fn visit_region(&mut self, r: Region<I>) {
            if let ty::ReVar(vid) = r.kind() {
                self.vars.insert(vid);
            }
        }
    }

    let ExternalConstraintsData { region_constraints, opaque_types, normalization_nested_goals } =
        external_constraints;

    // If we have a constraint like `'re: '?1`, where '?1 can name 're and '?1 appears
    // only on the RHS of region constraints, then this kind of constraint is also trivial,
    // since we're able to pick '?1 := glb('re, other_regions), and by definition of glb,
    // `'re: glb`.
    if let ExternalRegionConstraints::Old(r) = region_constraints
        && !r.is_empty()
    {
        let mut vis = NonTrivialVars::default();
        var_values.visit_with(&mut vis);
        // We have to visit each component of `external_constraints` individually here
        // because we skip the RHS of outlives constraints, and `TypeVisitor` doesn't
        // have a method we can easily override in order to do this.
        opaque_types.visit_with(&mut vis);
        normalization_nested_goals.visit_with(&mut vis);
        for (constraint, _) in r.iter() {
            match constraint {
                ty::RegionConstraint::Outlives(ty::OutlivesClause(sup, _)) => {
                    sup.visit_with(&mut vis)
                }
                ty::RegionConstraint::Eq(eq) => eq.visit_with(&mut vis),
            }
        }

        r.retain(|(outlives, _)| {
            if let ty::RegionConstraint::Outlives(ty::OutlivesClause(sup, re)) = *outlives
                && let Some(sup_re) = sup.as_region()
                && let ty::RegionKind::ReVar(vid) = re.kind()
                // This is only safe if we call `eager_resolve_vars` before calling,
                // this function, which we do.
                && delegate.universe_of_region(vid).unwrap()
                    .can_name(max_universe(&**delegate, sup_re))
            {
                vis.vars.contains(&vid)
            } else {
                true
            }
        });
    }
}

#[derive(Debug)]
enum RerunDecision {
    Yes,
    No,
    EagerlyPropagateToParent,
}

#[tracing::instrument(ret)]
fn should_rerun_after_erased_canonicalization<I: Interner>(
    AccessedOpaques { reason: _, rerun }: AccessedOpaques,
    original_typing_mode: TypingMode<I>,
    parent_opaque_types: &[(OpaqueTypeKey<I>, I::Ty)],
) -> RerunDecision {
    let any_opaque_has_infer_as_hidden = || {
        if parent_opaque_types.iter().any(|(_, ty)| ty.is_ty_var()) {
            RerunDecision::Yes
        } else {
            RerunDecision::No
        }
    };

    match (rerun, original_typing_mode) {
        // =============================
        (RerunCondition::Never, _) => RerunDecision::No,
        // =============================
        (_, TypingMode::ErasedNotCoherence(MayBeErased)) => RerunDecision::EagerlyPropagateToParent,
        // =============================
        // In coherence, we never switch to erased mode, so we will never register anything
        // in the rerun state, so we should've taken the first branch of this match
        (_, TypingMode::Coherence) => unreachable!(),
        // =============================
        (RerunCondition::Always, _) => RerunDecision::Yes,
        // =============================
        (
            RerunCondition::InPostAnalysis,
            TypingMode::PostAnalysis | TypingMode::Codegen | TypingMode::Reflection,
        ) => RerunDecision::Yes,
        (
            RerunCondition::InPostAnalysis,
            TypingMode::PostBorrowck { .. }
            | TypingMode::Typeck { .. }
            | TypingMode::PostTypeckThroughBorrowck { .. },
        ) => RerunDecision::No,
        // =============================
        (RerunCondition::AnyOpaqueHasInferAsHidden, TypingMode::Typeck { .. }) => {
            any_opaque_has_infer_as_hidden()
        }
        (
            RerunCondition::AnyOpaqueHasInferAsHidden,
            TypingMode::PostBorrowck { .. }
            | TypingMode::PostAnalysis
            | TypingMode::Codegen
            | TypingMode::Reflection
            | TypingMode::PostTypeckThroughBorrowck { .. },
        ) => RerunDecision::No,
        // =============================
        (
            RerunCondition::InPostAnalysisOrAnyOpaqueHasInferAsHidden,
            TypingMode::PostAnalysis | TypingMode::Codegen | TypingMode::Reflection,
        ) => RerunDecision::Yes,
        (RerunCondition::InPostAnalysisOrAnyOpaqueHasInferAsHidden, TypingMode::Typeck { .. }) => {
            any_opaque_has_infer_as_hidden()
        }
        (
            RerunCondition::InPostAnalysisOrAnyOpaqueHasInferAsHidden,
            TypingMode::PostBorrowck { .. } | TypingMode::PostTypeckThroughBorrowck { .. },
        ) => RerunDecision::No,
    }
}

/// Do not call this directly, use the `tcx` query instead.
pub fn evaluate_root_goal_for_proof_tree_raw_provider<
    D: SolverDelegate<Interner = I>,
    I: Interner,
>(
    cx: I,
    canonical_goal: I::CanonicalInput,
    root_depth: usize,
) -> (QueryResult<I>, I::Probe, RequiredDepth) {
    let mut inspect = inspect::ProofTreeBuilder::new();
    let ((canonical_result, accessed_opaques), required_depth) =
        SearchGraph::<D>::evaluate_root_goal_for_proof_tree(
            cx,
            root_depth,
            canonical_goal,
            &mut inspect,
        );
    let final_revision = inspect.unwrap();

    assert!(!accessed_opaques.might_rerun());
    (canonical_result, cx.mk_probe(final_revision), required_depth)
}

/// Evaluate a goal to build a proof tree.
///
/// This is a copy of [EvalCtxt::evaluate_goal_raw] which avoids relying on the
/// [EvalCtxt] and uses a separate cache.
pub(super) fn evaluate_root_goal_for_proof_tree<D: SolverDelegate<Interner = I>, I: Interner>(
    delegate: &D,
    goal: Goal<I, I::Predicate>,
    origin_span: I::Span,
    root_depth: usize,
) -> (Result<NestedNormalizationGoals<I>, NoSolution>, inspect::GoalEvaluation<I>) {
    let opaque_types = delegate.clone_opaque_types_lookup_table();
    let (goal, opaque_types) = delegate.deeply_resolve_via_unification_table((goal, opaque_types));
    let typing_mode = delegate.typing_mode_raw().assert_not_erased();

    let (orig_values, canonical_goal) =
        canonicalize_goal(delegate, goal, &opaque_types, typing_mode.into());

    let (canonical_result, final_revision, required_depth) =
        delegate.cx().evaluate_root_goal_for_proof_tree_raw(canonical_goal, root_depth);

    let proof_tree = inspect::GoalEvaluation {
        uncanonicalized_goal: goal,
        orig_values,
        final_revision,
        result: canonical_result,
        required_depth,
    };

    let response = match canonical_result {
        Err(e) => return (Err(e), proof_tree),
        Ok(response) => response,
    };

    let (normalization_nested_goals, _certainty) = instantiate_and_apply_query_response(
        delegate,
        &proof_tree.orig_values,
        response,
        canonical_goal.canonical.var_kinds,
        origin_span,
    );

    (Ok(normalization_nested_goals), proof_tree)
}
