//! Computes a projection goal for inherent associated types,
//! `#![feature(checked_type_aliases)]` and `#![feature(type_alias_impl_trait)]`.
//!
//! Since a free alias is never ambiguous, this just computes the `type_of` of
//! the alias and registers the where-clauses of the type alias.

use rustc_type_ir::solve::QueryResultOrRerunNonErased;
use rustc_type_ir::{self as ty, Interner, Unnormalized};

use crate::delegate::SolverDelegate;
use crate::solve::{Certainty, EvalCtxt, Goal, GoalSource};

impl<D, I> EvalCtxt<'_, D>
where
    D: SolverDelegate<Interner = I>,
    I: Interner,
{
    pub(super) fn normalize_free_alias(
        &mut self,
        goal: Goal<I, ty::ProjectionClause<I>>,
    ) -> QueryResultOrRerunNonErased<I> {
        let cx = self.cx();
        let free_alias = goal.predicate.projection_term;

        // Check where clauses
        self.add_goals(
            GoalSource::Misc,
            cx.clauses_of(free_alias.expect_free_def_id().into())
                .iter_instantiated(cx, free_alias.args)
                .map(Unnormalized::skip_norm_wip)
                .map(|clause| goal.with(cx, clause)),
        )?;

        let actual = match free_alias.kind {
            ty::AliasTermKind::FreeTy { def_id } => {
                let free = cx.type_of(def_id.into()).instantiate(cx, free_alias.args);
                let free = self.normalize(goal.param_env, free)?;
                free.into()
            }
            ty::AliasTermKind::FreeConst { def_id }
                if let Some(free) = cx.const_of_item(ty::AliasConstKind::Free { def_id }) =>
            {
                let free = free.instantiate(cx, free_alias.args);
                let free = self.normalize(goal.param_env, free)?;
                free.into()
            }
            ty::AliasTermKind::FreeConst { .. } => {
                // It is invalid to call CTFE if the clauses do not hold. Bail if they don't.
                self.try_evaluate_added_goals()?;

                return self.evaluate_const(
                    goal.param_env,
                    free_alias,
                    goal.predicate.term,
                    free_alias.expect_ct(),
                );
            }
            kind => panic!("expected free alias, found {kind:?}"),
        };

        self.push_const_arg_has_type_goal(goal.param_env, goal.predicate.projection_term, actual)?;
        self.eq(goal.param_env, goal.predicate.term, actual)?;
        self.evaluate_added_goals_and_make_canonical_response(Certainty::Yes)
    }
}
