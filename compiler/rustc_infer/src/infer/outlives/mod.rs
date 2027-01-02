//! Various code related to computing outlives relations.

use std::iter;

use rustc_data_structures::undo_log::UndoLogs;
use rustc_middle::traits::query::OutlivesBound;
use rustc_middle::ty::{self, TyCtxt};
use rustc_type_ir::CallerBoundsIterator;
use tracing::instrument;

use self::env::OutlivesEnvironment;
use self::obligations::is_decomposed_type_outlives;
use super::region_constraints::{LegacyRegionConstraintData, RegionConstraintData, UndoLog};
use super::{InferCtxt, RegionResolutionError};
use crate::infer::free_regions::RegionRelations;
use crate::infer::region_constraints::{Constraint, ConstraintKind};
use crate::infer::{SolverRegionConstraint, SubregionOrigin, lexical_region_resolve};

pub mod env;
pub mod obligations;
pub mod test_type_match;
pub(crate) mod verify;

#[instrument(level = "debug", skip(param_env))]
pub fn explicit_outlives_bounds<'tcx>(
    param_env: ty::ParamEnv<'tcx>,
) -> impl Iterator<Item = OutlivesBound<'tcx>> {
    param_env
        .caller_bounds()
        .non_trait_clauses()
        .iter()
        .filter_map(ty::Clause::as_region_outlives_clause)
        .filter_map(ty::Binder::no_bound_vars)
        .map(|ty::OutlivesClause(r_a, r_b)| OutlivesBound::RegionSubRegion(r_b, r_a))
}

impl<'tcx> InferCtxt<'tcx> {
    /// Process the region constraints and return any errors that
    /// result. After this, no more unification operations should be
    /// done -- or the compiler will panic -- but it is legal to use
    /// `deeply_resolve_ignoring_regions` as well as `fully_resolve`.
    ///
    /// Don't call this directly unless you know what you're doing.
    /// You probably want to use `resolve_regions` instead.
    #[must_use]
    pub fn resolve_regions_with_outlives_env(
        &self,
        outlives_env: &OutlivesEnvironment<'tcx>,
    ) -> Vec<RegionResolutionError<'tcx>> {
        // With the new solver all type outlives should already be decomposed when registering them.
        // The only exception is `AutoTraitFinder`, which still uses the old solver. It directly
        // calls `process_registered_type_outlives_constraints` instead.
        if self.tcx.next_trait_solver_globally() {
            for constraint in self.inner.borrow().type_outlives_constraints() {
                assert!(
                    is_decomposed_type_outlives(constraint.sup_type),
                    "should have been decomposed: {constraint:?}",
                );
            }
        }

        self.process_registered_type_outlives_constraints(outlives_env);

        let mut storage = {
            let mut inner = self.inner.borrow_mut();
            let inner = &mut *inner;
            assert!(
                self.tainted_by_errors().is_some() || inner.type_outlives_constraints.is_empty(),
                "type_outlives_constraints not empty: {:#?}",
                inner.type_outlives_constraints,
            );
            assert!(!UndoLogs::<UndoLog<'_>>::in_snapshot(&inner.undo_log));
            inner.region_constraint_storage.take().expect("regions already resolved")
        };

        let region_rels = &RegionRelations::new(self.tcx, outlives_env.free_region_map());

        // FIXME(-Zassumptions-on-binders): We probably should rewrite regionck to not use
        // `Constraint(Kind)` after yeeting the legacy constraints. That's a little bit involved.
        let legacy_data = if self.tcx.assumptions_on_binders_any() {
            use rustc_type_ir::region_constraint::LeafRegionConstraint::*;
            let convert_leaf = |(c, span)| {
                match c {
                    RegionOutlives(r1, r2) => {
                        // Opposite order in regions' sub relation.
                        let kind = match (r2.is_var(), r1.is_var()) {
                            (true, true) => ConstraintKind::VarSubVar,
                            (true, false) => ConstraintKind::VarSubReg,
                            (false, true) => ConstraintKind::RegSubVar,
                            (false, false) => ConstraintKind::RegSubReg,
                        };
                        let constraint = Constraint {
                            kind,
                            sub: r2,
                            sup: r1,
                            visible_for_leak_check: ty::VisibleForLeakCheck::Unreachable,
                        };
                        let origin = SubregionOrigin::SolverRegionConstraint(span);
                        Some((constraint, origin))
                    }
                    // Emit an error if the region constraint is ambiguous at this stage.
                    Ambiguity => {
                        self.dcx()
                            .span_err(
                                span,
                                "unable to satisfy constraints involving placeholders due to unknown implied bounds",
                            );
                        None
                    }
                    AliasOutlives(_, _)
                    | AliasTyOutlivesViaEnv(_)
                    | PlaceholderTyOutlives(_, _) => unreachable!(),
                }
            };

            // FIXME(-Zassumptions-on-binders): actually implement OR as an  OR
            let leafs = |c: SolverRegionConstraint<'tcx>| {
                c.and_constraint.into_iter().chain(
                    c.or_constraint
                        .into_iter()
                        .flat_map(|and_constraint| and_constraint.into_iter()),
                )
            };

            let solver_data = std::mem::take(storage.data.unwrap_solver_mut());
            let constraints = solver_data
                .constraints
                .into_iter()
                .flat_map(|(c, _)| leafs(c))
                .filter_map(convert_leaf)
                .collect();
            LegacyRegionConstraintData { constraints, verifys: solver_data.verifys }
        } else {
            storage.data.unwrap_legacy_mut().constraints = storage
                .data
                .unwrap_legacy()
                .constraints
                .iter()
                .flat_map(|(constraint, origin)| {
                    constraint.iter_outlives().zip(iter::repeat_with(|| origin.clone()))
                })
                .collect();

            // Filter out any region-region outlives assumptions that are implied by
            // coroutine well-formedness.
            if self.tcx.sess.opts.unstable_opts.higher_ranked_assumptions {
                storage.data.unwrap_legacy_mut().constraints.retain(|(c, _)| match c.kind {
                    ConstraintKind::RegSubReg => !outlives_env
                        .higher_ranked_assumptions()
                        .contains(&ty::OutlivesClause(c.sup.into(), c.sub)),

                    ConstraintKind::VarSubVar
                    | ConstraintKind::RegSubVar
                    | ConstraintKind::VarSubReg => true,

                    ConstraintKind::VarEqVar
                    | ConstraintKind::VarEqReg
                    | ConstraintKind::RegEqReg => {
                        unreachable!();
                    }
                });
            }
            std::mem::take(storage.data.unwrap_legacy_mut())
        };

        let (lexical_region_resolutions, errors) =
            lexical_region_resolve::resolve(region_rels, storage.var_infos, legacy_data);
        let old_value = self.lexical_region_resolutions.replace(Some(lexical_region_resolutions));
        assert!(old_value.is_none());

        errors
    }

    /// Obtains (and clears) the current set of region
    /// constraints. The inference context is still usable: further
    /// unifications will simply add new constraints.
    ///
    /// This method is not meant to be used with normal lexical region
    /// resolution. Rather, it is used in the NLL mode as a kind of
    /// interim hack: basically we run normal type-check and generate
    /// region constraints as normal, but then we take them and
    /// translate them into the form that the NLL solver
    /// understands. See the NLL module for mode details.
    pub fn take_and_reset_region_constraints(&self) -> LegacyRegionConstraintData<'tcx> {
        assert!(
            self.inner.borrow().type_outlives_constraints.is_empty(),
            "type_outlives_constraints not empty: {:#?}",
            self.inner.borrow().type_outlives_constraints
        );
        assert!(
            self.inner.borrow().region_assumptions.is_empty(),
            "region_assumptions not empty: {:#?}",
            self.inner.borrow().region_assumptions
        );

        self.inner.borrow_mut().unwrap_region_constraints().take_and_reset_data()
    }

    pub fn take_solver_region_constraints(
        &self,
    ) -> Option<Box<rustc_type_ir::region_constraint::RegionConstraint<TyCtxt<'tcx>>>> {
        assert!(!self.in_snapshot(), "cannot take solver region constraints in a snapshot");
        if !self.tcx.assumptions_on_binders_any() {
            return None;
        }
        let constraint =
            self.inner.borrow_mut().unwrap_region_constraints().take_and_reset_solver_data();
        if constraint.is_true() { None } else { Some(Box::new(constraint.without_spans())) }
    }

    /// Gives temporary access to the region constraint data.
    pub fn with_region_constraints<R>(
        &self,
        op: impl FnOnce(&RegionConstraintData<'tcx>) -> R,
    ) -> R {
        let mut inner = self.inner.borrow_mut();
        op(inner.unwrap_region_constraints().data())
    }
}
