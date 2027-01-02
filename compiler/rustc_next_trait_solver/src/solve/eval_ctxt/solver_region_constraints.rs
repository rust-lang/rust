//! Logic for `-Zassumptions-on-binders` stuff

#[cfg(feature = "nightly")]
use rustc_data_structures::transitive_relation::TransitiveRelationBuilder;
use rustc_type_ir::predicates::Predicate;
#[cfg(not(feature = "nightly"))]
use rustc_type_ir::region_constraint::TransitiveRelationBuilder;
use rustc_type_ir::region_constraint::{Assumptions, eagerly_handle_placeholders_in_universe};
use rustc_type_ir::{
    ClauseKind, Const, InferCtxtLike, Interner, TypeVisitable, TypeVisitableExt, TypeVisitor,
    UniverseIndex,
};
use tracing::{debug, instrument};

use crate::delegate::SolverDelegate;
use crate::solve::{Certainty, EvalCtxt, Goal, NoSolution};

/// Logic for `-Zassumptions-on-binders` stuff
impl<'a, D, I> EvalCtxt<'a, D>
where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    /// Computes the assumptions associated with a binder for use in eagerly handling placeholders when
    /// exiting the binder. Though, right now we do not actually handle placeholders when exiting binders,
    /// instead we handle placeholders when computing the final response for the goal being computed.
    #[instrument(level = "debug", skip(self), ret)]
    pub(super) fn region_assumptions_for_placeholders_in_universe(
        &mut self,
        t: impl TypeVisitable<I>,
        u: UniverseIndex,
        param_env: I::ParamEnv,
    ) -> Option<Assumptions<I>> {
        assert!(self.cx().assumptions_on_binders_any());

        struct RawAssumptions<'a, 'b, D: SolverDelegate<Interner = I>, I: Interner> {
            ecx: &'a mut EvalCtxt<'b, D, I>,
            param_env: I::ParamEnv,
            out: Vec<Goal<I, Predicate<I>>>,
        }

        impl<D, I> TypeVisitor<I> for RawAssumptions<'_, '_, D, I>
        where
            I: Interner,
            D: SolverDelegate<Interner = I>,
        {
            type Result = ();

            fn visit_ty(&mut self, t: I::Ty) {
                self.out.extend(
                    self.ecx
                        .well_formed_goals(self.param_env, t.into())
                        .ok()
                        .flatten()
                        .unwrap_or(vec![Goal::new(
                            self.ecx.cx(),
                            self.param_env,
                            ClauseKind::WellFormed(t.into()),
                        )])
                        .into_iter(),
                );
            }

            fn visit_const(&mut self, c: Const<I>) {
                self.out.extend(
                    self.ecx
                        .well_formed_goals(self.param_env, c.into())
                        .ok()
                        .flatten()
                        .unwrap_or(vec![Goal::new(
                            self.ecx.cx(),
                            self.param_env,
                            ClauseKind::WellFormed(c.into()),
                        )])
                        .into_iter(),
                );
            }
        }

        let mut reqs_builder = RawAssumptions { ecx: self, param_env, out: vec![] };
        t.visit_with(&mut reqs_builder);
        let reqs = reqs_builder.out;

        // If there are inference variables in type outlives then we may not be able
        // to elaborate to the full set of implied bounds right now. To avoid incorrectly
        // NoSolution'ing when lifting constraints to a lower universe due to no usable
        // assumptions, we just bail here.
        //
        // This is somewhat imprecise as if both the infer var and the outlived region are
        // in a lower universe than the binder we're computing assumptions for then it doesn't
        // really matter as we wouldn't use those outlives as assumptions anyway.
        if reqs.iter().any(|goal| {
            // We don't care about region infers as they can't be further destructured
            goal.predicate.has_non_region_infer()
        }) {
            return None;
        }

        // FIXME(-Zassumptions-on-binders): we need to normalize here/somewhere
        // as we assume the type outlives assumptions only have rigid types :>
        //
        // `Assumptions::new` elaborates, restricts the clauses to `u` and picks out the
        // outlives ones for us, so we just hand over everything the requirements gave us.
        let clauses = reqs.into_iter().filter_map(|goal| goal.predicate.as_clause());

        Some(Assumptions::new(
            &**self.delegate,
            clauses,
            TransitiveRelationBuilder::default().freeze(),
            u,
        ))
    }

    #[instrument(level = "debug", skip(self), ret)]
    pub(super) fn eagerly_handle_placeholders(&mut self) -> Result<Certainty, NoSolution> {
        let constraint = self.delegate.get_solver_region_constraint();

        // Query inputs are always canonicalized in the root universe, so every universe above
        // it was entered inside of this query.
        let smallest_universe = UniverseIndex::ROOT.next_universe();
        let largest_universe = self.delegate.universe();
        debug!("smallest_universe={smallest_universe:#?}, largest_universe={largest_universe:#?}");

        // We rely on placeholder assumptions to evaluate region constraints with placeholders.
        // But we can fail to compute assumptions due to unresolved type variables. In that case,
        // we conservatively bail with ambiguity.
        //
        // FIXME(-Zassumptions-on-binders): this is not the behaviour we want long term for the
        // minimal coroutine mode. Only coroutine witness binders whose assumptions failed to
        // compute should be ambiguous, and only when the constraints actually mention them.
        if !self.delegate.has_placeholder_assumptions((smallest_universe..=largest_universe).into())
        {
            return Ok(Certainty::AMBIGUOUS);
        }

        // Walk around that `Step` trait is nightly only.
        let constraint = (smallest_universe.index()..=largest_universe.index())
            .map(UniverseIndex::from_usize)
            .rev()
            .fold(constraint, |constraint, u| {
                eagerly_handle_placeholders_in_universe(&**self.delegate, constraint, u)
            });

        debug!("final constraint={:?}", constraint);
        self.delegate.overwrite_solver_region_constraint(constraint.clone(), self.origin_span);

        if constraint.is_false() {
            Err(NoSolution)
        } else if constraint.is_ambig() {
            Ok(Certainty::AMBIGUOUS)
        } else {
            Ok(Certainty::Yes)
        }
    }
}
