use rustc_data_structures::frozen::Frozen;
use rustc_data_structures::transitive_relation::{TransitiveRelation, TransitiveRelationBuilder};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::LocalDefId;
use rustc_infer::infer::canonical::{OriginalQueryValues, QueryRegionConstraints};
use rustc_infer::infer::outlives::env::RegionBoundPairs;
use rustc_infer::infer::region_constraints::GenericKind;
use rustc_infer::infer::{InferOk, outlives};
use rustc_infer::traits::ObligationCause;
use rustc_infer::traits::query::MirBorrowckImpliedOutlivesBounds;
use rustc_infer::traits::query::type_op::Normalize;
use rustc_middle::mir::ConstraintCategory;
use rustc_middle::traits::query::OutlivesBound;
use rustc_middle::ty::{self, CallerBoundsIterator, RegionVid, Ty, TypeVisitableExt};
use rustc_span::{ErrorGuaranteed, Span};
use rustc_trait_selection::solve::NoSolution;
use rustc_trait_selection::traits::query::type_op;
use tracing::{debug, instrument};
use type_op::TypeOpOutput;

use crate::BorrowckInferCtxt;
use crate::implied_bounds::implied_bounds_query_var_values;
use crate::type_check::{Locations, MirTypeckRegionConstraints, constraint_conversion};
use crate::universal_regions::UniversalRegions;

#[derive(Debug)]
#[derive(Clone)] // FIXME(#146079)
pub(crate) struct UniversalRegionRelations<'tcx> {
    pub(crate) universal_regions: UniversalRegions<'tcx>,

    /// Stores the outlives relations that are known to hold from the
    /// implied bounds, in-scope where-clauses, and that sort of
    /// thing.
    pub(crate) outlives: TransitiveRelation<RegionVid>,

    /// This is the `<=` relation; that is, if `a: b`, then `b <= a`,
    /// and we store that here. This is useful when figuring out how
    /// to express some local region in terms of external regions our
    /// caller will understand.
    inverse_outlives: TransitiveRelation<RegionVid>,
}

/// As part of computing the free region relations, we also have to
/// normalize the input-output types, which we then need later. So we
/// return those. This vector consists of first the input types and
/// then the output type as the last element.
type NormalizedInputsAndOutput<'tcx> = Vec<Ty<'tcx>>;

pub(crate) struct CreateResult<'tcx> {
    pub(crate) universal_region_relations: Frozen<UniversalRegionRelations<'tcx>>,
    pub(crate) region_bound_pairs: Frozen<RegionBoundPairs<'tcx>>,
    pub(crate) known_type_outlives_obligations: Frozen<Vec<ty::PolyTypeOutlivesClause<'tcx>>>,
    pub(crate) normalized_inputs_and_output: NormalizedInputsAndOutput<'tcx>,
}

pub(crate) fn create<'tcx>(
    infcx: &BorrowckInferCtxt<'tcx>,
    universal_regions: UniversalRegions<'tcx>,
    constraints: &mut MirTypeckRegionConstraints<'tcx>,
) -> CreateResult<'tcx> {
    UniversalRegionRelationsBuilder {
        infcx,
        constraints,
        universal_regions,
        region_bound_pairs: Default::default(),
        outlives: Default::default(),
        inverse_outlives: Default::default(),
    }
    .create()
}

impl UniversalRegionRelations<'_> {
    /// Given two universal regions, returns the postdominating
    /// upper-bound (effectively the least upper bound).
    ///
    /// (See `TransitiveRelation::postdom_upper_bound` for details on
    /// the postdominating upper bound in general.)
    pub(crate) fn postdom_upper_bound(&self, fr1: RegionVid, fr2: RegionVid) -> RegionVid {
        assert!(self.universal_regions.is_universal_region(fr1));
        assert!(self.universal_regions.is_universal_region(fr2));
        self.inverse_outlives
            .postdom_upper_bound(fr1, fr2)
            .unwrap_or(self.universal_regions.fr_static)
    }

    /// Finds an "upper bound" for `fr` that is not local. In other
    /// words, returns the smallest (*) known region `fr1` that (a)
    /// outlives `fr` and (b) is not local.
    ///
    /// (*) If there are multiple competing choices, we return all of them.
    pub(crate) fn non_local_upper_bounds(&self, fr: RegionVid) -> Vec<RegionVid> {
        debug!("non_local_upper_bound(fr={:?})", fr);
        let res = self.non_local_bounds(&self.inverse_outlives, fr);
        assert!(!res.is_empty(), "can't find an upper bound!?");
        res
    }

    /// Finds a "lower bound" for `fr` that is not local. In other
    /// words, returns the largest (*) known region `fr1` that (a) is
    /// outlived by `fr` and (b) is not local.
    ///
    /// (*) If there are multiple competing choices, we return all of them.
    pub(crate) fn non_local_lower_bounds(&self, fr: RegionVid) -> Vec<RegionVid> {
        debug!("non_local_lower_bound(fr={:?})", fr);
        self.non_local_bounds(&self.outlives, fr)
    }

    /// Helper for `non_local_upper_bounds` and `non_local_lower_bounds`.
    /// Repeatedly invokes `postdom_parent` until we find something that is not
    /// local. Returns `None` if we never do so.
    fn non_local_bounds(
        &self,
        relation: &TransitiveRelation<RegionVid>,
        fr0: RegionVid,
    ) -> Vec<RegionVid> {
        // This method assumes that `fr0` is one of the universally
        // quantified region variables.
        assert!(self.universal_regions.is_universal_region(fr0));

        let mut external_parents = vec![];

        let mut queue = vec![relation.minimal_scc_representative(fr0)];

        // Keep expanding `fr` into its parents until we reach
        // non-local regions.
        while let Some(fr) = queue.pop() {
            if !self.universal_regions.is_local_free_region(fr) {
                external_parents.push(fr);
                continue;
            }

            queue.extend(relation.parents(fr));
        }

        debug!("non_local_bound: external_parents={:?}", external_parents);

        external_parents
    }

    /// Returns `true` if fr1 is known to outlive fr2.
    ///
    /// This will only ever be true for universally quantified regions.
    pub(crate) fn outlives(&self, fr1: RegionVid, fr2: RegionVid) -> bool {
        self.outlives.contains(fr1, fr2)
    }

    /// Returns `true` if fr1 is known to equal fr2.
    ///
    /// This will only ever be true for universally quantified regions.
    pub(crate) fn equal(&self, fr1: RegionVid, fr2: RegionVid) -> bool {
        self.outlives.contains(fr1, fr2) && self.outlives.contains(fr2, fr1)
    }

    /// Returns a vector of free regions `x` such that `fr1: x` is
    /// known to hold.
    pub(crate) fn regions_outlived_by(&self, fr1: RegionVid) -> Vec<RegionVid> {
        self.outlives.reachable_from(fr1)
    }

    /// Returns the _non-transitive_ set of known `outlives` constraints between free regions.
    pub(crate) fn known_outlives(&self) -> impl Iterator<Item = (RegionVid, RegionVid)> {
        self.outlives.base_edges()
    }
}

struct UniversalRegionRelationsBuilder<'a, 'tcx> {
    infcx: &'a BorrowckInferCtxt<'tcx>,
    universal_regions: UniversalRegions<'tcx>,
    constraints: &'a mut MirTypeckRegionConstraints<'tcx>,

    // outputs:
    outlives: TransitiveRelationBuilder<RegionVid>,
    inverse_outlives: TransitiveRelationBuilder<RegionVid>,
    region_bound_pairs: RegionBoundPairs<'tcx>,
}

impl<'tcx> UniversalRegionRelationsBuilder<'_, 'tcx> {
    /// Records in the `outlives_relation` (and
    /// `inverse_outlives_relation`) that `fr_a: fr_b`.
    fn relate_universal_regions(&mut self, fr_a: RegionVid, fr_b: RegionVid) {
        debug!("relate_universal_regions: fr_a={:?} outlives fr_b={:?}", fr_a, fr_b);
        self.outlives.add(fr_a, fr_b);
        self.inverse_outlives.add(fr_b, fr_a);
    }

    // FIXME(#160491): Remove this once the new implied bounds impl is through FCP.
    #[instrument(level = "debug", skip(self))]
    pub(crate) fn create_old(mut self) -> CreateResult<'tcx> {
        let tcx = self.infcx.tcx;
        let defining_ty_def_id = self.universal_regions.defining_ty.def_id().expect_local();
        let span = tcx.def_span(defining_ty_def_id);

        // Insert the `'a: 'b` we know from the predicates.
        // This does not consider the type-outlives.
        let param_env = self.infcx.param_env;
        self.add_outlives_bounds(outlives::explicit_outlives_bounds(param_env));

        // - outlives is reflexive, so `'r: 'r` for every region `'r`
        // - `'static: 'r` for every region `'r`
        // - `'r: 'fn_body` for every (other) universally quantified
        //   region `'r`, all of which are provided by our caller
        let fr_static = self.universal_regions.fr_static;
        let fr_fn_body = self.universal_regions.fr_fn_body;
        for fr in self.universal_regions.universal_regions_iter() {
            debug!("build: relating free region {:?} to itself and to 'static", fr);
            self.relate_universal_regions(fr, fr);
            self.relate_universal_regions(fr_static, fr);
            self.relate_universal_regions(fr, fr_fn_body);
        }

        // Normalize the assumptions we use to borrowck the program.
        let mut constraints = vec![];
        let mut known_type_outlives_obligations = vec![];
        for bound in param_env.caller_bounds().non_trait_clauses().iter() {
            if let Some(outlives) = bound.as_type_outlives_clause() {
                known_type_outlives_obligations.push(outlives);
            };
        }

        let unnormalized_input_output_tys = self
            .universal_regions
            .unnormalized_input_tys
            .iter()
            .cloned()
            .chain(Some(self.universal_regions.unnormalized_output_ty));

        // For each of the input/output types:
        // - Normalize the type. This will create some region
        //   constraints, which we buffer up because we are
        //   not ready to process them yet.
        // - Then compute the implied bounds. This will adjust
        //   the `region_bound_pairs` and so forth.
        // - After this is done, we'll register the constraints in
        //   the `BorrowckInferCtxt`. Checking these constraints is
        //   handled later by actual borrow checking.
        let mut normalized_inputs_and_output =
            Vec::with_capacity(self.universal_regions.unnormalized_input_tys.len() + 1);
        for ty in unnormalized_input_output_tys {
            debug!("build: input_or_output={:?}", ty);
            // We add implied bounds from both the unnormalized and normalized ty.
            // See issue #87748
            let constraints_unnorm = self.add_implied_bounds(ty, span);
            if let Some(c) = constraints_unnorm {
                constraints.push(c)
            }
            let TypeOpOutput { output: norm_ty, constraints: constraints_normalize, .. } = self
                .infcx
                .fully_perform(Normalize { value: ty::Unnormalized::new_wip(ty) }, span)
                .unwrap_or_else(|guar| TypeOpOutput {
                    output: Ty::new_error(self.infcx.tcx, guar),
                    constraints: None,
                    error_info: None,
                });
            if let Some(c) = constraints_normalize {
                constraints.push(c)
            }

            // Currently `implied_outlives_bounds` will normalize the provided
            // `Ty`, despite this it's still important to normalize the ty ourselves
            // as normalization may introduce new region variables (#136547).
            //
            // If we do not add implied bounds for the type involving these new
            // region variables then we'll wind up with the normalized form of
            // the signature having not-wf types due to unsatisfied region
            // constraints.
            //
            // Note: we need this in examples like
            // ```
            // trait Foo {
            //   type Bar;
            //   fn foo(&self) -> &Self::Bar;
            // }
            // impl Foo for () {
            //   type Bar = ();
            //   fn foo(&self) -> &() {}
            // }
            // ```
            // Both &Self::Bar and &() are WF
            if ty != norm_ty {
                let constraints_norm = self.add_implied_bounds(norm_ty, span);
                if let Some(c) = constraints_norm {
                    constraints.push(c)
                }
            }

            normalized_inputs_and_output.push(norm_ty);
        }

        // Add implied bounds from impl header.
        //
        // We don't use `assumed_wf_types` to source the entire set of implied bounds for
        // a few reasons:
        // - `DefiningTy` for closure has the `&'env Self` type while `assumed_wf_types` doesn't
        // - We compute implied bounds from the unnormalized types in the `DefiningTy` but do not
        //   do so for types in impl headers
        // - We must compute the normalized signature and then compute implied bounds from that
        //   in order to connect any unconstrained region vars created during normalization to
        //   the types of the locals corresponding to the inputs and outputs of the item. (#136547)
        if matches!(tcx.def_kind(defining_ty_def_id), DefKind::AssocFn | DefKind::AssocConst) {
            for &(ty, _) in tcx.assumed_wf_types(tcx.local_parent(defining_ty_def_id)) {
                let result: Result<_, ErrorGuaranteed> = self
                    .infcx
                    .fully_perform(Normalize { value: ty::Unnormalized::new_wip(ty) }, span);
                let Ok(TypeOpOutput { output: norm_ty, constraints: c, .. }) = result else {
                    continue;
                };

                constraints.extend(c);

                // We currently add implied bounds from the normalized ty only.
                // This is more conservative and matches wfcheck behavior.
                let c = self.add_implied_bounds(norm_ty, span);
                constraints.extend(c);
            }
        }

        for c in constraints {
            constraint_conversion::ConstraintConversion::new(
                self.infcx,
                &self.universal_regions,
                &self.region_bound_pairs,
                &known_type_outlives_obligations,
                Locations::All(span),
                span,
                ConstraintCategory::Internal,
                self.constraints,
            )
            .convert_all(c);
        }

        CreateResult {
            universal_region_relations: Frozen::freeze(UniversalRegionRelations {
                universal_regions: self.universal_regions,
                outlives: self.outlives.freeze(),
                inverse_outlives: self.inverse_outlives.freeze(),
            }),
            known_type_outlives_obligations: Frozen::freeze(known_type_outlives_obligations),
            region_bound_pairs: Frozen::freeze(self.region_bound_pairs),
            normalized_inputs_and_output,
        }
    }

    #[instrument(level = "debug", skip(self))]
    pub(crate) fn create(mut self) -> CreateResult<'tcx> {
        if !self.infcx.next_trait_solver() {
            return self.create_old();
        }

        let tcx = self.infcx.tcx;
        let body_def_id = self.universal_regions.defining_ty.def_id().expect_local();
        let span = tcx.def_span(body_def_id);

        // Insert the `'a: 'b` we know from the predicates.
        // This does not consider the type-outlives.
        let param_env = self.infcx.param_env;
        self.add_outlives_bounds(outlives::explicit_outlives_bounds(param_env));

        // - outlives is reflexive, so `'r: 'r` for every region `'r`
        // - `'static: 'r` for every region `'r`
        // - `'r: 'fn_body` for every (other) universally quantified
        //   region `'r`, all of which are provided by our caller
        let fr_static = self.universal_regions.fr_static;
        let fr_fn_body = self.universal_regions.fr_fn_body;
        for fr in self.universal_regions.universal_regions_iter() {
            debug!("build: relating free region {:?} to itself and to 'static", fr);
            self.relate_universal_regions(fr, fr);
            self.relate_universal_regions(fr_static, fr);
            self.relate_universal_regions(fr, fr_fn_body);
        }

        // Normalize the assumptions we use to borrowck the program.
        let mut constraints = vec![];
        let mut known_type_outlives_obligations = vec![];
        for bound in param_env.caller_bounds().non_trait_clauses().iter() {
            if let Some(outlives) = bound.as_type_outlives_clause() {
                known_type_outlives_obligations.push(outlives);
            };
        }

        let unnormalized_input_output_tys: Vec<_> = self
            .universal_regions
            .unnormalized_input_tys
            .iter()
            .cloned()
            .chain(Some(self.universal_regions.unnormalized_output_ty))
            .collect();

        // Compute the implied bounds of the current function based on its signature.
        let query_normalized_inputs_and_output = self.compute_implied_bounds(
            body_def_id,
            span,
            unnormalized_input_output_tys,
            &mut constraints,
        );

        // We need to renormalize the signature returned by the implied bounds query. This
        // query normalizes the signature in a context which does not define any opaque types
        // while this current function does actually reveal opaque types.
        //
        // We will later equate this signature with the type of the arguments and return local
        // of this MIR body, so we need to normalize again.
        //
        // This does assume that `unnormalized_input_output_tys` would normalize to the same
        // thing as `query_normalized_inputs_and_output`.
        let mut normalized_inputs_and_output =
            Vec::with_capacity(self.universal_regions.unnormalized_input_tys.len() + 1);
        for ty in query_normalized_inputs_and_output {
            let ty = ty::set_aliases_to_non_rigid(tcx, ty);
            let TypeOpOutput { output: norm_ty, constraints: constraints_normalize, .. } = self
                .infcx
                .fully_perform(Normalize { value: ty }, span)
                .unwrap_or_else(|guar| TypeOpOutput {
                    output: Ty::new_error(self.infcx.tcx, guar),
                    constraints: None,
                    error_info: None,
                });
            if let Some(c) = constraints_normalize {
                constraints.push(c)
            }

            normalized_inputs_and_output.push(norm_ty);
        }

        for c in constraints {
            constraint_conversion::ConstraintConversion::new(
                self.infcx,
                &self.universal_regions,
                &self.region_bound_pairs,
                &known_type_outlives_obligations,
                Locations::All(span),
                span,
                ConstraintCategory::Internal,
                self.constraints,
            )
            .convert_all(c);
        }

        CreateResult {
            universal_region_relations: Frozen::freeze(UniversalRegionRelations {
                universal_regions: self.universal_regions,
                outlives: self.outlives.freeze(),
                inverse_outlives: self.inverse_outlives.freeze(),
            }),
            known_type_outlives_obligations: Frozen::freeze(known_type_outlives_obligations),
            region_bound_pairs: Frozen::freeze(self.region_bound_pairs),
            normalized_inputs_and_output,
        }
    }

    /// Computes the implied bounds for the current body by using a separate query.
    /// This is necessary as we need to make sure that all implied bounds are checked
    /// by the user of this item.
    ///
    /// If we're a defining scope but can be used by caller which does not define the
    /// same opaques, we must not get any assumptions from the hidden type of an opaque
    /// type in our signature. We avoid this by computing implied bounds in a different
    /// context which cannot normalize opaque types if we're in a typeck root.
    ///
    /// This also returns the function signature as normalized in that separate environment
    /// which we then renormalize. This is necessary to correctly handle implied bounds
    /// involving unconstrained regions due to #136547.
    fn compute_implied_bounds(
        &mut self,
        body_def_id: LocalDefId,
        span: Span,
        unnormalized_inputs_and_output: Vec<Ty<'tcx>>,
        constraints: &mut Vec<&QueryRegionConstraints<'tcx>>,
    ) -> Vec<Ty<'tcx>> {
        let infcx = self.infcx;
        let tcx = infcx.tcx;
        let var_values =
            implied_bounds_query_var_values(tcx, &unnormalized_inputs_and_output, |region| {
                self.universal_regions.is_external_free_region(region.as_var())
            });
        let original_query_values = OriginalQueryValues { var_values, ..Default::default() };
        match tcx.mir_borrowck_implied_outlives_bounds(body_def_id) {
            Ok(canonical_result) => {
                // `instantiate_nll_query_response_and_region_obligations` should never fail
                // here as all our `var_values` are unique generic parameters.
                let mut query_constraints = QueryRegionConstraints::default();
                let InferOk { value, obligations } = self
                    .infcx
                    .instantiate_nll_query_response_and_region_obligations(
                        &ObligationCause::dummy_with_span(span),
                        infcx.param_env,
                        &original_query_values,
                        canonical_result,
                        &mut query_constraints,
                    )
                    .unwrap();
                if !query_constraints.is_empty() {
                    constraints.push(infcx.tcx.arena.alloc(query_constraints));
                };

                // `mir_borrowck_implied_outlives_bounds` for nested bodies can result in
                // defining uses of opaques.
                for obligation in obligations {
                    let predicate = obligation.predicate;
                    match infcx
                        .fully_perform(type_op::prove_predicate::ProvePredicate { predicate }, span)
                    {
                        Ok(TypeOpOutput { constraints: obligation_constraints, .. }) => {
                            if let Some(c) = obligation_constraints {
                                constraints.push(c);
                            }
                        }
                        Err(guar) => self.infcx.set_tainted_by_errors(guar),
                    }
                }

                let (
                    MirBorrowckImpliedOutlivesBounds {
                        outlives_bounds,
                        normalized_inputs_and_output,
                    },
                    certainty,
                ) = value;

                // FIXME(-Znext-solver): We're ignoring the certainty here, this feels off.
                let _ = certainty;

                // Because of #109628, we may have unexpected placeholders. Ignore them!
                // FIXME(#109628): panic in this case once the issue is fixed.
                let bounds = outlives_bounds.into_iter().filter(|bound| !bound.has_placeholders());

                // We intentionally do not renormalize `bounds` while in the defining scope.
                // While we must not look into opaque types for implied bounds, we must also not
                // treat an `impl Sized + static: 'static` implied bound as a way to prove that
                // the underlying hidden type is `'static`. Doing so would be unsound. This is
                // not an ideal way as it results in assumptions which are unusable as aliases
                // are incorrectly marked as rigid, but it's the easiest way to get the desired
                // behavior.
                //
                // See tests/ui/traits/next-solver/opaques/implied-bounds-cyclic-reasoning.rs.
                self.add_outlives_bounds(bounds);

                normalized_inputs_and_output
            }
            Err(NoSolution) => {
                self.infcx.dcx().span_delayed_bug(
                    span,
                    format!("error computing implied bounds {body_def_id:?}"),
                );
                unnormalized_inputs_and_output
            }
        }
    }

    // FIXME(#160491): Remove this once the new implied bounds impl is through FCP.
    #[instrument(level = "debug", skip(self))]
    fn add_implied_bounds(
        &mut self,
        ty: Ty<'tcx>,
        span: Span,
    ) -> Option<&'tcx QueryRegionConstraints<'tcx>> {
        let TypeOpOutput { output: bounds, constraints, .. } = self
            .infcx
            .fully_perform(type_op::ImpliedOutlivesBounds { ty }, span)
            .map_err(|_: ErrorGuaranteed| debug!("failed to compute implied bounds {:?}", ty))
            .ok()?;
        debug!(?bounds, ?constraints);
        // Because of #109628, we may have unexpected placeholders. Ignore them!
        // FIXME(#109628): panic in this case once the issue is fixed.
        let bounds = bounds.into_iter().filter(|bound| !bound.has_placeholders());
        self.add_outlives_bounds(bounds);
        constraints
    }

    /// Registers the `OutlivesBound` items from `outlives_bounds` in
    /// the outlives relation as well as the region-bound pairs
    /// listing.
    fn add_outlives_bounds<I>(&mut self, outlives_bounds: I)
    where
        I: IntoIterator<Item = OutlivesBound<'tcx>>,
    {
        for outlives_bound in outlives_bounds {
            debug!("add_outlives_bounds(bound={:?})", outlives_bound);

            match outlives_bound {
                OutlivesBound::RegionSubRegion(ra, rb) => {
                    // The bound says that `r1 <= r2`; we store `r2: r1`.
                    let r1 = self.universal_regions.to_region_vid(ra);
                    let r2 = self.universal_regions.to_region_vid(rb);
                    if !(self.universal_regions.is_universal_region(r1)
                        || self.universal_regions.is_universal_region(r2))
                    {
                        assert!(false, "case one: {} <= {}", ra, rb);
                    }
                    self.relate_universal_regions(r2, r1);
                }

                OutlivesBound::RegionSubParam(r_a, param_b) => {
                    let r1 = self.universal_regions.to_region_vid(r_a);
                    if !self.universal_regions.is_universal_region(r1) {
                        assert!(false, "case two: {} <= {}", r_a, param_b);
                    }
                    self.region_bound_pairs
                        .insert(ty::OutlivesClause(GenericKind::Param(param_b), r_a));
                }

                OutlivesBound::RegionSubAlias(r_a, alias_b) => {
                    let r1 = self.universal_regions.to_region_vid(r_a);
                    if !self.universal_regions.is_universal_region(r1) {
                        assert!(false, "case three: {} <= {}", r_a, alias_b);
                    }
                    self.region_bound_pairs
                        .insert(ty::OutlivesClause(GenericKind::Alias(alias_b), r_a));
                }
            }
        }
    }
}
