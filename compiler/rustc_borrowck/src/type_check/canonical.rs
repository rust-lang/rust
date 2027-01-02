use std::fmt;

use rustc_errors::ErrorGuaranteed;
use rustc_infer::infer::canonical::Canonical;
use rustc_infer::infer::outlives::env::RegionBoundPairs;
use rustc_infer::traits::Obligation;
use rustc_middle::mir::{Body, ConstraintCategory};
use rustc_middle::ty::{self, Ty, TyCtxt, TypeFoldable, TypeVisitableExt, Unnormalized, Upcast};
use rustc_span::def_id::DefId;
use rustc_span::{Span, bug};
use rustc_trait_selection::traits::ObligationCause;
use rustc_trait_selection::traits::query::type_op::custom::FallibleCustomTypeOp;
use rustc_trait_selection::traits::query::type_op::{self, TypeOpOutput};
use tracing::{debug, instrument};

use super::{Locations, NormalizeLocation, TypeChecker};
use crate::BorrowckInferCtxt;
use crate::diagnostics::ToUniverseInfo;
use crate::type_check::{MirTypeckRegionConstraints, constraint_conversion};
use crate::universal_regions::UniversalRegions;

#[instrument(skip(infcx, constraints, op), level = "trace")]
pub(crate) fn fully_perform_op_raw<'tcx, R: fmt::Debug, Op>(
    infcx: &BorrowckInferCtxt<'tcx>,
    body: &Body<'tcx>,
    universal_regions: &UniversalRegions<'tcx>,
    region_bound_pairs: &RegionBoundPairs<'tcx>,
    known_type_outlives_obligations: &[ty::PolyTypeOutlivesClause<'tcx>],
    constraints: &mut MirTypeckRegionConstraints<'tcx>,
    locations: Locations,
    category: ConstraintCategory<'tcx>,
    op: Op,
) -> Result<R, ErrorGuaranteed>
where
    Op: type_op::TypeOp<'tcx, Output = R>,
    Op::ErrorInfo: ToUniverseInfo<'tcx>,
{
    let old_universe = infcx.universe();

    let TypeOpOutput { output, constraints: query_constraints, error_info } =
        op.fully_perform(infcx, infcx.root_def_id, locations.span(body))?;
    if cfg!(debug_assertions) {
        let data = infcx.take_and_reset_region_constraints();
        if !data.is_empty() {
            panic!("leftover region constraints: {data:#?}");
        }
    }

    debug!(?output, ?query_constraints);

    if let Some(data) = query_constraints {
        constraint_conversion::ConstraintConversion::new(
            infcx,
            universal_regions,
            region_bound_pairs,
            known_type_outlives_obligations,
            locations,
            locations.span(body),
            category,
            constraints,
        )
        .convert_all(data);
    }

    // If the query has created new universes and errors are going to be emitted, register the
    // cause of these new universes for improved diagnostics.
    let universe = infcx.universe();
    if old_universe != universe
        && let Some(error_info) = error_info
    {
        let universe_info = error_info.to_universe_info(old_universe);
        for u in (old_universe + 1)..=universe {
            constraints.universe_causes.insert(u, universe_info.clone());
        }
    }

    Ok(output)
}

impl<'a, 'tcx> TypeChecker<'a, 'tcx> {
    /// Given some operation `op` that manipulates types, proves
    /// predicates, or otherwise uses the inference context, executes
    /// `op` and then executes all the further obligations that `op`
    /// returns. This will yield a set of outlives constraints amongst
    /// regions which are extracted and stored as having occurred at
    /// `locations`.
    ///
    /// **Any `rustc_infer::infer` operations that might generate region
    /// constraints should occur within this method so that those
    /// constraints can be properly localized!**
    #[instrument(skip(self, op), level = "trace")]
    pub(super) fn fully_perform_op<R: fmt::Debug, Op>(
        &mut self,
        locations: Locations,
        category: ConstraintCategory<'tcx>,
        op: Op,
    ) -> Result<R, ErrorGuaranteed>
    where
        Op: type_op::TypeOp<'tcx, Output = R>,
        Op::ErrorInfo: ToUniverseInfo<'tcx>,
    {
        fully_perform_op_raw(
            self.infcx,
            self.body,
            self.universal_regions,
            self.region_bound_pairs,
            self.known_type_outlives_obligations,
            self.constraints,
            locations,
            category,
            op,
        )
    }

    pub(super) fn instantiate_canonical<T>(
        &mut self,
        span: Span,
        canonical: &Canonical<'tcx, T>,
    ) -> T
    where
        T: TypeFoldable<TyCtxt<'tcx>>,
    {
        let (instantiated, _) = self.infcx.instantiate_canonical(span, canonical);
        instantiated
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn prove_trait_ref(
        &mut self,
        trait_ref: ty::TraitRef<'tcx>,
        locations: Locations,
        category: ConstraintCategory<'tcx>,
    ) {
        self.prove_clause(
            ty::ClauseKind::Trait(ty::TraitClause {
                trait_ref,
                polarity: ty::ClausePolarity::Positive,
            }),
            locations,
            category,
        );
    }

    #[instrument(level = "debug", skip(self))]
    pub(super) fn normalize_and_prove_instantiated_clauses(
        &mut self,
        def_id: DefId,
        instantiated_clauses: ty::InstantiatedClauses<'tcx>,
        locations: Locations,
    ) {
        for (clause, span) in instantiated_clauses {
            debug!(?span, ?clause);
            let category = ConstraintCategory::Predicate(span, def_id);
            let clause = self.normalize_with_category(clause, locations, category);
            self.prove_clause(clause, locations, category);
        }
    }

    pub(super) fn prove_clauses(
        &mut self,
        clauses: impl IntoIterator<Item: Upcast<TyCtxt<'tcx>, ty::Clause<'tcx>> + std::fmt::Debug>,
        locations: Locations,
        category: ConstraintCategory<'tcx>,
    ) {
        for clause in clauses {
            self.prove_clause(clause, locations, category);
        }
    }

    /// Proves and asserts that a predicate holds.
    /// Errors may be emitted that are only dependent on region constraints.
    /// However, errors that are not dependent on region constraints are emitted as a delayed bug,
    /// since those should have already been emitted earlier in the compiler.
    /// If this is undesirable and errors should be emitted properly,
    /// use [`prove_fallible_predicate`](Self::prove_fallible_predicate).
    #[instrument(skip(self), level = "debug")]
    pub(super) fn prove_clause(
        &mut self,
        clause: impl Upcast<TyCtxt<'tcx>, ty::Clause<'tcx>> + std::fmt::Debug,
        locations: Locations,
        category: ConstraintCategory<'tcx>,
    ) {
        let param_env = self.infcx.param_env;
        let clause = clause.upcast(self.tcx());
        let predicate = clause.as_predicate();
        let _: Result<(), ErrorGuaranteed> = self.fully_perform_op(
            locations,
            category,
            param_env.and(type_op::prove_predicate::ProvePredicate { predicate }),
        );

        // Opaques can have implied bounds from their parents. Due to the
        // higher-ranked `Send` bug (and maybe others), we can't add these
        // implied bounds to the opaques directly (see #167796). So, we add
        // them *here*, so that we at least consider them when proving that the
        // alias is WF in MIR (which will mean that we register any subsequent
        // outlives bounds in the correct place for borrowck, which motivates
        // this change).
        if let ty::ClauseKind::WellFormed(term) = clause.kind().skip_binder()
            && term.has_aliases()
        {
            self.prove_opaque_implied_bounds(term, locations, category);
        }
    }

    fn prove_opaque_implied_bounds(
        &mut self,
        term: ty::Term<'tcx>,
        locations: Locations,
        category: ConstraintCategory<'tcx>,
    ) {
        let tcx = self.tcx();
        for arg in term.walk() {
            let Some(ty) = arg.as_type() else { continue };
            let ty::Alias(_, alias) = ty.kind() else { continue };
            let opaque_def_id = match alias.kind {
                ty::Opaque { def_id } => def_id,
                ty::Projection { def_id }
                    if let Some(ty::ImplTraitInTraitData::Trait { opaque_def_id, .. }) =
                        tcx.opt_rpitit_info(def_id) =>
                {
                    opaque_def_id
                }
                _ => continue,
            };
            for &(clause, _) in tcx.opaque_inferred_outlives_of(opaque_def_id) {
                let clause = ty::EarlyBinder::bind(tcx, clause).instantiate(tcx, alias.args);
                if !clause.has_escaping_bound_vars() {
                    let clause = self.normalize_with_category(clause, locations, category);
                    self.prove_clause(clause, locations, category);
                }
            }
        }
    }

    /// Certain proofs (e.g. `Move`) may error during MIR typeck for reasons that
    /// are unrelated to regions. Unlike [`prove_clause`](Self::prove_clause),
    /// this API reports those errors properly.
    #[allow(unused)]
    pub(super) fn prove_fallible_predicate(
        &mut self,
        predicate: impl Upcast<TyCtxt<'tcx>, ty::Predicate<'tcx>> + std::fmt::Debug,
        locations: Locations,
        category: ConstraintCategory<'tcx>,
    ) {
        let span = self.last_span;
        let predicate = predicate.upcast(self.tcx());
        let op = FallibleCustomTypeOp::new(
            |ocx| {
                ocx.register_obligation(Obligation::new(
                    ocx.infcx.tcx,
                    ObligationCause::dummy_with_span(span),
                    self.infcx.param_env,
                    predicate,
                ));
                Ok(())
            },
            "fallible type op",
        );

        let _: Result<_, ErrorGuaranteed> = self.fully_perform_op(locations, category, op);
    }

    pub(super) fn normalize<T>(
        &mut self,
        value: Unnormalized<'tcx, T>,
        location: impl NormalizeLocation,
    ) -> T
    where
        T: type_op::normalize::Normalizable<'tcx> + fmt::Display + Copy + 'tcx,
    {
        self.normalize_with_category(value, location, ConstraintCategory::Boring)
    }

    pub(super) fn deeply_normalize<T>(
        &mut self,
        value: Unnormalized<'tcx, T>,
        location: impl NormalizeLocation,
    ) -> Result<T, ErrorGuaranteed>
    where
        T: type_op::normalize::Normalizable<'tcx> + fmt::Display + Copy + 'tcx,
    {
        self.fully_perform_op(
            location.to_locations(),
            ConstraintCategory::Boring,
            self.infcx.param_env.and(type_op::normalize::Normalize { value }),
        )
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn normalize_with_category<T>(
        &mut self,
        value: Unnormalized<'tcx, T>,
        location: impl NormalizeLocation,
        category: ConstraintCategory<'tcx>,
    ) -> T
    where
        T: type_op::normalize::Normalizable<'tcx> + fmt::Display + Copy + 'tcx,
    {
        let param_env = self.infcx.param_env;
        let result: Result<_, ErrorGuaranteed> = self.fully_perform_op(
            location.to_locations(),
            category,
            param_env.and(type_op::normalize::Normalize { value }),
        );
        result.unwrap_or(value.skip_norm_wip())
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn struct_tail(
        &mut self,
        ty: Ty<'tcx>,
        location: impl NormalizeLocation,
    ) -> Ty<'tcx> {
        let tcx = self.tcx();
        let body = self.body;

        let cause = ObligationCause::misc(
            location.to_locations().span(body),
            body.source.def_id().expect_local(),
        );

        let mut normalize = |ty| self.normalize(ty, location);
        tcx.struct_tail_raw(ty, &cause, &mut normalize, || {})
    }

    #[instrument(skip(self), level = "debug")]
    pub(super) fn ascribe_user_type(
        &mut self,
        mir_ty: Ty<'tcx>,
        user_ty: ty::UserType<'tcx>,
        span: Span,
    ) {
        let _: Result<_, ErrorGuaranteed> = self.fully_perform_op(
            Locations::All(span),
            ConstraintCategory::Boring,
            self.infcx
                .param_env
                .and(type_op::ascribe_user_type::AscribeUserType { mir_ty, user_ty }),
        );
    }

    /// *Incorrectly* skips the WF checks we normally do in `ascribe_user_type`.
    ///
    /// FIXME(#104478, #104477): This is a hack for backward-compatibility.
    #[instrument(skip(self), level = "debug")]
    pub(super) fn ascribe_user_type_skip_wf(
        &mut self,
        mir_ty: Ty<'tcx>,
        user_ty: ty::UserType<'tcx>,
        span: Span,
    ) {
        let ty::UserTypeKind::Ty(user_ty) = user_ty.kind else { bug!() };

        // A fast path for a common case with closure input/output types.
        if let ty::Infer(_) = user_ty.kind() {
            self.eq_types(user_ty, mir_ty, Locations::All(span), ConstraintCategory::Boring)
                .unwrap();
            return;
        }

        // This is a hack. `body.local_decls` are not necessarily normalized in the old
        // solver due to not deeply normalizing in writeback. So we must re-normalize here.
        //
        // I am not sure of a test case where this actually matters. There is a similar
        // hack in `equate_inputs_and_outputs` which does have associated test cases.
        let mir_ty = match self.infcx.next_trait_solver() {
            true => mir_ty,
            false => self.normalize(Unnormalized::new_wip(mir_ty), Locations::All(span)),
        };

        let cause = ObligationCause::dummy_with_span(span);
        let param_env = self.infcx.param_env;
        let _: Result<_, ErrorGuaranteed> = self.fully_perform_op(
            Locations::All(span),
            ConstraintCategory::Boring,
            type_op::custom::CustomTypeOp::new(
                |ocx| {
                    // The `AscribeUserType` query would normally emit a wf
                    // obligation for the unnormalized user_ty here. This is
                    // where the "incorrectly skips the WF checks we normally do"
                    // happens
                    let user_ty = ocx.normalize(&cause, param_env, Unnormalized::new_wip(user_ty));
                    ocx.eq(&cause, param_env, user_ty, mir_ty)?;
                    Ok(())
                },
                "ascribe_user_type_skip_wf",
            ),
        );
    }
}
