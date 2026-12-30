use rustc_data_structures::fx::{FxHashSet, FxIndexSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_index::bit_set::DenseBitSet;
use rustc_infer::infer::outlives::env::OutlivesEnvironment;
use rustc_infer::infer::region_constraints::GenericKind;
use rustc_infer::infer::{SubregionOrigin, TyCtxtInferExt, TypeOutlivesConstraint};
use rustc_middle::ty::{
    self, CallerBoundsIterator, Flags, ImplTraitInTraitData, Ty, TyCtxt, TypeSuperVisitable,
    TypeVisitable, TypeVisitableExt, TypeVisitor, TypingMode,
};
use rustc_span::{DUMMY_SP, bug};
use smallvec::SmallVec;

use crate::infer::outlives::test_type_match;
use crate::infer::region_constraints::VerifyIfEq;
use crate::regions::OutlivesEnvironmentBuildExt;

struct GenericArgCollector<'a, 'tcx>(&'a mut FxIndexSet<ty::GenericArg<'tcx>>);

impl<'tcx> TypeVisitor<TyCtxt<'tcx>> for GenericArgCollector<'_, 'tcx> {
    fn visit_ty(&mut self, t: Ty<'tcx>) {
        if matches!(t.kind(), ty::Param(_)) {
            self.0.insert(t.into());
        }
        t.super_visit_with(self);
    }

    fn visit_region(&mut self, r: ty::Region<'tcx>) {
        self.0.insert(r.into());
    }
}

/// Given a known `OutlivesEnvironment`, do we know that an arg outlives the region.
fn arg_known_to_outlive<'tcx>(
    tcx: TyCtxt<'tcx>,
    outlives_env: &OutlivesEnvironment<'tcx>,
    arg: ty::GenericArg<'tcx>,
    region: ty::Region<'tcx>,
) -> bool {
    // This is copied from `test_region_obligations`, but calls
    // `infcx.resolve_regions_with_outlives_env` instead of `infcx.resolve_regions`.

    // Unfortunately, we have to use a new `InferCtxt` each call, because
    // region constraints get added and solved there and we need to test each
    // call individually.
    let infcx = tcx.infer_ctxt().build(TypingMode::non_body_analysis());

    match arg.kind() {
        ty::GenericArgKind::Type(ty) => {
            infcx.register_type_outlives_constraint_inner(TypeOutlivesConstraint {
                sub_region: region,
                sup_type: ty,
                origin: SubregionOrigin::RelateParamBound(DUMMY_SP, ty, None),
            });
        }
        ty::GenericArgKind::Lifetime(lt) => {
            infcx.sub_regions(
                SubregionOrigin::RelateRegionParamBound(DUMMY_SP, None),
                region,
                lt,
                ty::VisibleForLeakCheck::Unreachable,
            );
        }
        ty::GenericArgKind::Const(..) => return false,
    }

    let errors = infcx.resolve_regions_with_outlives_env(outlives_env);
    tracing::debug!(?errors);

    // If we were able to prove that the type outlives the region without
    // an error, it must be because of the implied or explicit bounds...
    errors.is_empty()
}

#[tracing::instrument(level = "debug", skip(tcx), ret)]
pub(crate) fn captured_args_for_opaque<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
) -> DenseBitSet<u32> {
    let self_identity_args = ty::GenericArgs::identity_for_item(tcx, def_id);
    let generics = tcx.generics_of(def_id);
    let mut live_args = DenseBitSet::new_empty(self_identity_args.len());

    let opaque = ty::OpaqueTypeKey { def_id, args: self_identity_args };
    for (arg_idx, arg) in opaque.iter_captured_args(tcx) {
        live_args.insert(arg_idx as u32);
        if arg_idx < generics.parent_count {
            continue;
        }
        let Some(opaque_region) = arg.as_region() else { continue };

        // The *parent* arg for a captured opaque lifetime is also live (although it is bivariant).
        match opaque_region.kind() {
            ty::ReEarlyParam(ebr) => {
                let region_def_id = generics.param_at(ebr.index as usize, tcx).def_id;
                let parent_region =
                    tcx.map_opaque_lifetime_to_parent_lifetime(region_def_id.expect_local());
                if let ty::ReEarlyParam(ebr) = parent_region.kind() {
                    live_args.insert(ebr.index);
                }
            }
            _ => panic!("unexpected opaque lifetime `{opaque_region}`"),
        };
    }

    live_args
}

/// For a given alias type, this returns the set of indices into the identity generic args that
/// are relevant for liveness, that can be inferred from outlives bounds on the
/// alias itself, and the explicit and implicit outlives clauses of the alias.
/// Callers should use the indices with the concrete args of the alias.
///
/// There are three cases to consider:
/// 1. If there are *no* outlives bounds, then all args are potentially live.
/// 2. If there is a `'static` outlives bound, then we know that all args are
///    irrelevant, so we return an empty set.
/// 3. If there are *any* outlives bounds, then we find any args that are known
///    to outlive those bounds, since those are the args whose regions the
///    underlying type could capture.
#[tracing::instrument(level = "debug", skip(tcx), ret)]
pub(crate) fn live_args_for_alias_from_outlives_bounds<'tcx>(
    tcx: TyCtxt<'tcx>,
    kind: ty::AliasTyKind<'tcx>,
) -> DenseBitSet<u32> {
    let def_id = match kind {
        ty::AliasTyKind::Projection { def_id }
        | ty::AliasTyKind::Inherent { def_id }
        | ty::AliasTyKind::Opaque { def_id }
        | ty::AliasTyKind::Free { def_id } => def_id,
    };
    let self_identity_args = ty::GenericArgs::identity_for_item(tcx, def_id);

    // We first want to collect the outlives bounds of the alias.
    let bounds = tcx.item_bounds(def_id).instantiate_identity().skip_norm_wip();
    tracing::debug!(?bounds);
    let alias_ty = Ty::new_alias(
        tcx,
        ty::IsRigid::No,
        ty::AliasTy::new_from_args(tcx, kind, self_identity_args),
    );
    let outlives_regions: Vec<_> = bounds
        .iter()
        .filter_map(|clause| {
            let ty::OutlivesClause(ty, region) = clause.as_type_outlives_clause()?.skip_binder();
            if ty != alias_ty {
                return None;
            }

            // Opaques can't have higher-ranked outlives item bounds. Higher-ranked item bounds
            // for GATs are instantiated with the GAT identity params, so the alias doesn't
            // contain any bound regions. If the region is bound, the alias outlives everything.
            // For example: `for<'a> Self::Assoc<'non_bound>: 'a`.
            if region.is_bound() { Some(tcx.lifetimes.re_static) } else { Some(region) }
        })
        .collect();
    tracing::debug!(?outlives_regions);

    // If there are no outlives bounds, then all captured args are potentially live.
    if outlives_regions.is_empty() {
        return match tcx.def_kind(def_id) {
            DefKind::OpaqueTy => tcx.captured_args_for_opaque(def_id).clone(),
            DefKind::AssocTy
                if let Some(ImplTraitInTraitData::Trait { fn_def_id: _, opaque_def_id }) =
                    tcx.opt_rpitit_info(def_id) =>
            {
                tcx.captured_args_for_opaque(opaque_def_id).clone()
            }
            DefKind::AssocTy | DefKind::TyAlias => {
                DenseBitSet::new_filled(self_identity_args.len())
            }
            kind => {
                bug!(
                    "improper def_kind {kind:?} passed to `live_args_for_alias_from_outlives_bounds`"
                )
            }
        };
    }

    // If any of the outlives bounds are `'static`, then we know the alias
    // doesn't capture *any* regions, so we can skip visiting any regions at all.
    //
    // I was originally a bit concerned about something like `'a: 'static`, and
    // whether or not we need to mark `'a` as live. I don't think that we do.
    //
    // To dig in a bit: Think about the function using this alias. For the alias
    // to be well-formed, then it must be proven that the arg (`'a` in this case)
    // outlives `'static`. Well, if that is proven *once*, then it must be true
    // across the entire function (because `'static` is free).
    //
    // I think this similarly applies to any other free region, like `'a: 'b`
    // where `'b` is *also* free. Though, we of course can't know *here* which
    // regions are going to be instantiated with free regions.
    if outlives_regions.contains(&tcx.lifetimes.re_static) {
        tracing::debug!("alias has a 'static outlives bound, so skipping visiting any regions");
        return DenseBitSet::new_empty(self_identity_args.len());
    }

    // Okay, so we know we have some outlives bounds, and that none of them are `'static`.
    // Now, we need to find all other potentially-live args, those that outlive
    // an outlives-bound region. `live_args_for_alias_params` does this
    // for us, and in the case of opaques only includes *captured* regions, too.

    let args_known_to_outlive = tcx.live_args_for_alias_params(def_id);
    tracing::debug!(?args_known_to_outlive);
    let mut live_args = DenseBitSet::new_filled(self_identity_args.len());
    for outlives_region in outlives_regions {
        let Some(outlives_params) = args_known_to_outlive
            .iter()
            .find(|(idx, _)| self_identity_args[*idx].as_region() == Some(outlives_region))
        else {
            continue;
        };
        live_args.intersect(&outlives_params.1);
    }
    live_args
}

/// For each region param of this alias compute the indices of the identity args
/// that are known to outlive it, given only the alias's declared where-clauses.
///
/// Note: for opaques (including synthetic associated types from RPITITs),
/// the outlives relationships are identified in the context of the *parent*,
/// since bounds and well-formed types are not lowered.
#[tracing::instrument(level = "debug", skip(tcx), ret)]
pub(crate) fn live_args_for_alias_params<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
) -> Vec<(usize, DenseBitSet<u32>)> {
    match tcx.def_kind(def_id) {
        DefKind::OpaqueTy => live_args_for_opaque_params(tcx, def_id),
        DefKind::AssocTy
            if let Some(ImplTraitInTraitData::Trait { fn_def_id: _, opaque_def_id }) =
                tcx.opt_rpitit_info(def_id.to_def_id()) =>
        {
            live_args_for_opaque_params(tcx, opaque_def_id.expect_local())
        }
        DefKind::AssocTy | DefKind::TyAlias => live_args_for_non_opaque_params(tcx, def_id),
        kind => {
            bug!("improper def_kind {kind:?} passed to `live_args_for_alias_from_outlives_bounds`")
        }
    }
}

/// Computes what args must be live for each captured region (if they are in the)
/// outlives bound of an alias. For each captured region:
/// - First compute the set of known args that outlive that region
/// - Then add any args in aliases that are known to outlive that region
/// - Then add any args from trait or projection bounds in the alias environment containing that region
/// - Then compute the transitive set
fn live_args_for_alias_params_inner<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    param_env: ty::ParamEnv<'tcx>,
    mut wf_tys: FxIndexSet<Ty<'tcx>>,
    arg_count: usize,
    // The set of outlived *parent* regions and the corresponding indices in the *opaque* generics
    outlived_regions: &[(ty::Region<'tcx>, usize)],
    // The set of captured *parent* args and the corresponding indices in the *opaque* generics
    captured_args: &[(ty::GenericArg<'tcx>, usize)],
) -> Vec<(usize, DenseBitSet<u32>)> {
    if outlived_regions.is_empty() {
        return Vec::new();
    }

    // This is more a technical limitation than a logical one. In the implied
    // bounds computation we replace universal regions with region vars. So if we
    // equate regions during implied bounds computation (see the
    // `equality-implied-liveness` test), then we can lose known constraints. We
    // shouldn't need this if/when we change hir implied bounds computation to not
    // replace universal regions with region vars (as mir implied bounds does).
    for ty in wf_tys.clone() {
        let mut walker = ty.walk();
        while let Some(arg) = walker.next() {
            let Some(subty) = arg.as_type() else { continue };
            if subty.has_escaping_bound_vars() {
                walker.skip_current_subtree();
                continue;
            }
            wf_tys.insert(subty);
        }
    }

    let infcx = tcx.infer_ctxt().build(ty::TypingMode::non_body_analysis());
    let outlives_env = OutlivesEnvironment::new(&infcx, def_id, param_env, wf_tys.iter().copied());
    let free_region_map = outlives_env.free_region_map();
    let re_static = tcx.lifetimes.re_static;
    let region_outlives = |sup: ty::Region<'tcx>, sub: ty::Region<'tcx>| {
        sub.is_free()
            && sup.is_free()
            && !free_region_map.sub_free_regions(tcx, re_static, sup)
            && free_region_map.sub_free_regions(tcx, sub, sup)
    };

    let mut live_by_outlives = Vec::new();
    for &(outlived_region, outlived_arg_idx) in outlived_regions {
        let mut outliving_args = DenseBitSet::new_empty(arg_count);

        // First, collect all args that are known to outlive the outlives
        // region (from the environment - both implied and explicit bounds).
        for &(arg, arg_idx) in captured_args {
            if arg_known_to_outlive(tcx, &outlives_env, arg, outlived_region) {
                outliving_args.insert(arg_idx as u32);
            }
        }

        // Then, go through any outlives clauses where an alias is known to outlive
        // the outlives region, and mark all args in that alias as live.
        let mut alias_args = FxIndexSet::default();
        for &ty::OutlivesClause(kind, region) in outlives_env.region_bound_pairs() {
            if !region_outlives(region, outlived_region) {
                continue;
            }
            let GenericKind::Alias(alias) = kind else { continue };
            alias.visit_with(&mut GenericArgCollector(&mut alias_args));
        }
        for &clause in outlives_env.known_type_outlives() {
            let ty::OutlivesClause(ty, region) = clause.skip_binder();
            if !region_outlives(region, outlived_region) {
                continue;
            }
            let ty::Alias(_, alias) = ty.kind() else { continue };
            alias.visit_with(&mut GenericArgCollector(&mut alias_args));
        }
        for &(arg, arg_idx) in captured_args {
            if alias_args.contains(&arg) {
                outliving_args.insert(arg_idx as u32);
            }
        }

        // Add the args found in trait and projection clauses
        for clause in param_env.caller_bounds().all_clauses(tcx).iter() {
            let mut args_in_bound = FxIndexSet::default();
            if matches!(
                clause.skip_binder(),
                ty::ClauseKind::Trait(_) | ty::ClauseKind::Projection(_)
            ) && clause
                .has_type_flags(ty::TypeFlags::HAS_FREE_LOCAL_REGIONS | ty::TypeFlags::HAS_RE_BOUND)
            {
                clause.visit_with(&mut GenericArgCollector(&mut args_in_bound));
            }
            if !args_in_bound.contains(&ty::GenericArg::from(outlived_region)) {
                continue;
            }
            for (captured_arg, captured_arg_idx) in captured_args.iter() {
                if args_in_bound.contains(captured_arg) {
                    outliving_args.insert(*captured_arg_idx as u32);
                }
            }
        }

        live_by_outlives.push((outlived_arg_idx, outliving_args));
    }

    // Finally, extend live args transitively
    let direct_live_by_outlives = live_by_outlives.clone();
    for (_, live_args) in &mut live_by_outlives {
        let mut changed = true;
        while changed {
            changed = false;
            for (outlived_arg_idx, outliving_args) in &direct_live_by_outlives {
                if live_args.contains(*outlived_arg_idx as u32) {
                    changed |= live_args.union(outliving_args);
                }
            }
        }
    }

    live_by_outlives
}

/// For each *captured* region of this alias, compute the *captured* identity
/// args that are known to outlive it, given the definition of the opaque type
/// in the the *parent* context.
///
/// Some examples:
/// ```ignore (illustrative)
/// // Returns `[('a, ['a]), ('b, ['b])]`
/// fn foo<'a, 'b>() -> impl Sized + use<'a, 'b> {}
///
/// // Returns `[('a, ['a]), ('b, ['b])]`
/// fn foo<'a: 'a, 'b>() -> impl Sized + use<'a, 'b> {}
///
/// // Returns `[('a, ['a])]`
/// fn foo<'a, 'b>() -> impl Sized + use<'a> {}
///
/// // Returns `[('a, ['a, 'b]), ('b, ['b])]`
/// fn foo<'a, 'b: 'a>() -> impl Sized + use<'a, 'b> {}
///
/// // Returns `[('a, ['a, 'b]), ('b, ['b])]`
/// fn foo<'a, 'b>(_: &'a &'b ()) -> impl Sized + use<'a, 'b> {}
/// ```
///
/// Importantly:
///   - *All* captured regions are considered (not just those in outlives bounds)
///   - It doesn't matter if the captured region is early-bound or late-bound
#[tracing::instrument(level = "debug", skip(tcx), ret)]
pub(crate) fn live_args_for_opaque_params<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
) -> Vec<(usize, DenseBitSet<u32>)> {
    let self_identity_args = ty::GenericArgs::identity_for_item(tcx, def_id);

    // For implied bounds, we need the set of WF types from the parents.
    //  - For functions, this is all the input and output types.
    //  - For type alias, there are no implied bounds, so this is empty.
    let parent_def_id = match tcx.opaque_ty_origin(def_id) {
        rustc_hir::OpaqueTyOrigin::FnReturn { parent, .. }
        | rustc_hir::OpaqueTyOrigin::AsyncFn { parent, .. }
        | rustc_hir::OpaqueTyOrigin::TyAlias { parent, .. } => parent,
    };
    let wf_tys = FxIndexSet::from_iter(
        tcx.assumed_wf_types(parent_def_id.expect_local()).iter().map(|(ty, _)| *ty),
    );
    let parent_param_env = tcx.param_env(parent_def_id);
    tracing::debug!(?parent_param_env);

    // Map the outlives regions to the parent regions.
    // If we have `fn foo<'a>() -> impl Sized + 'a`, then this gets lowered as
    // ```ignore (illustrative)
    // opaque foo_opaque<'a0>: Sized + 'a0;
    // fn foo<'a>() -> foo::<'a>::foo_opaque<'a> { ... }
    // ```
    // This maps `'a0` to `'a`, because that is what will be used to get the
    // explicit and implied outlives relations.
    //
    // I suppose, an alternative way to do this would be iterate through all the
    // *parent* regions and then find those that are captured. This should be
    // basically equivalent (except with the added frustration of needing to
    // build a `Region` from the opaque region's `LocalDefId`).
    let generics = tcx.generics_of(def_id);
    let mut parent_outlives_regions = Vec::with_capacity(generics.own_params.len());
    for (opaque_arg_idx, opaque_arg) in
        self_identity_args.iter().enumerate().skip(generics.parent_count)
    {
        let Some(opaque_region) = opaque_arg.as_region() else {
            continue;
        };
        let region_def_id = match opaque_region.kind() {
            ty::ReEarlyParam(ebr) => generics.param_at(ebr.index as usize, tcx).def_id,
            _ => panic!("unexpected region `{opaque_region}` in opaque bounds"),
        };
        let parent_region =
            tcx.map_opaque_lifetime_to_parent_lifetime(region_def_id.expect_local());
        tracing::debug!(?region_def_id, ?parent_region);
        parent_outlives_regions.push((parent_region, opaque_arg_idx));
    }
    tracing::debug!(?parent_outlives_regions);

    // Run the outlives test using parent arguments, but report the corresponding
    // positions in the opaque identity arguments.
    let mut captured_args = Vec::new();
    for (arg_idx, arg) in self_identity_args.as_slice()[..generics.parent_count].iter().enumerate()
    {
        if arg.as_type().is_some() {
            captured_args.push((*arg, arg_idx));
        }
    }
    for &(parent_region, opaque_arg_idx) in &parent_outlives_regions {
        captured_args.push((parent_region.into(), opaque_arg_idx));

        // Although the parent arg is bivariant, it still participates in
        // (invariant) outlives relationships.
        if let ty::ReEarlyParam(ebr) = parent_region.kind() {
            captured_args.push((parent_region.into(), ebr.index as usize));
        }
    }

    live_args_for_alias_params_inner(
        tcx,
        def_id,
        parent_param_env,
        wf_tys,
        self_identity_args.len(),
        &parent_outlives_regions,
        &captured_args,
    )
}

#[tracing::instrument(level = "debug", skip(tcx), ret)]
pub(crate) fn live_args_for_non_opaque_params<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
) -> Vec<(usize, DenseBitSet<u32>)> {
    let self_identity_args = ty::GenericArgs::identity_for_item(tcx, def_id);
    let param_env = tcx.param_env(def_id);
    tracing::debug!(?param_env);
    let wf_tys: FxIndexSet<_> = tcx.assumed_wf_types(def_id).iter().map(|(ty, _)| *ty).collect();
    let outlived_regions: Vec<_> = self_identity_args
        .iter()
        .enumerate()
        .filter_map(|(arg_idx, arg)| arg.as_region().map(|region| (region, arg_idx)))
        .collect();
    let args: Vec<_> = self_identity_args.iter().enumerate().map(|(idx, arg)| (arg, idx)).collect();

    live_args_for_alias_params_inner(
        tcx,
        def_id,
        param_env,
        wf_tys,
        self_identity_args.len(),
        &outlived_regions,
        &args,
    )
}

/// For a param-env clause `for<'v..> <T as Trait>::Assoc<..>: 'bound` that
/// applies to `ty` (an alias with `alias_def_id`), returns the set of indices into the
/// identity args that the underlying type could possibly capture, as restricted by this clause.
///
/// As an example, let's imagine we had the following associated type definition:
/// ```ignore (illustrative)
/// type Assoc<'a, 'b, 'c: 'a> = (&'a &'c (), &'b ());
/// ```
///
/// the following clause:
/// ```ignore (illustrative)
/// for<'x, 'y> T::Assoc<'x, 'x, 'y>: 'x
/// ```
///
/// We know from the clause alone that *given some substitution of `T:Assoc`*,
/// we know that it can capture either the first or the second region. However,
/// the bounds on the associated type itself additionally imply that the
/// third region can *also* be captured, because it outlives the first.
///
/// Now, let's assume we had this clause:
/// ```ignore (illustrative)
/// for<'x, 'y> T::Assoc<'x, 'y, 'x>: 'x
/// ```
///
/// Here, we know that `'a` and `'c` could be captured, but there is no outlives
/// relationship to `'b` for either of those, so the underlying type can't
/// capture any arg containing `'b`.
///
/// Note: because higher-ranked bounds don't have implications, there will be
/// some cases (like `for<'x, 'y, 'z> T::Assoc<'x, 'y, 'z>: 'x`) that won't
/// be satisfiable today, but the logic here should hold whenever there *is*.
///
/// Returns a filled set if the clause doesn't apply to `ty` or gives us no
/// information.
#[tracing::instrument(level = "debug", skip(tcx), ret)]
fn live_args_for_outlives_clause<'tcx>(
    tcx: TyCtxt<'tcx>,
    alias_def_id: DefId,
    ty: Ty<'tcx>,
    outlives: ty::Binder<'tcx, ty::TypeOutlivesClause<'tcx>>,
) -> DenseBitSet<u32> {
    let clause_identity_args = ty::GenericArgs::identity_for_item(tcx, alias_def_id);
    let no_restriction = || DenseBitSet::new_filled(clause_identity_args.len());

    // N.B. it's okay to skip the binder here (and in the rest of the function),
    // because all variables under binders do not escape
    let ty::Alias(_, ty::AliasTy { kind: clause_alias_kind, args: clause_args, .. }) =
        outlives.skip_binder().0.kind()
    else {
        return no_restriction();
    };
    let clause_def_id = match clause_alias_kind {
        ty::AliasTyKind::Projection { def_id }
        | ty::AliasTyKind::Inherent { def_id }
        | ty::AliasTyKind::Opaque { def_id }
        | ty::AliasTyKind::Free { def_id } => def_id,
    };
    if clause_def_id != alias_def_id {
        return no_restriction();
    }

    // Here, we're just using this to check if the clause *could apply* to `ty`,
    // but importantly we don't want to use the returned region, because that is
    // the "last visited" region in `ty` that matches the outlves bound. Actually,
    // we want *all* the identity regions in `ty` that match the outlives bound.
    let Some(_) = test_type_match::extract_verify_if_eq(
        tcx,
        &outlives.map_bound(|ty::OutlivesClause(ty, bound)| VerifyIfEq { ty, bound }),
        ty,
    ) else {
        return no_restriction();
    };

    let outlived_region = outlives.skip_binder().1;
    match outlived_region.kind() {
        // The underlying type must outlive `'static`, so it can't capture any of the args at all.
        //
        // Of course, you may ask: "what if the function has a `'a: 'static` bound?" See the corresponding
        // comment in `live_args_for_alias_from_outlives_bounds` for why we don't need to worry about that.
        ty::ReStatic => DenseBitSet::new_empty(clause_identity_args.len()),
        ty::ReBound(_, br) => {
            // The bound is one of the clause's higher-ranked vars. Find the arg
            // positions it occupies, then (at the alias's identity level) find
            // all args that are known to outlive one of those positions given
            // the alias's declared bounds -- only those can be captured by the
            // underlying type.
            let mut outlived_regions = Vec::new();
            for (clause_arg, (identity_arg_idx, _identity_arg)) in
                clause_args.iter().zip(clause_identity_args.iter().enumerate())
            {
                match clause_arg.kind() {
                    ty::GenericArgKind::Lifetime(r) => {
                        if let ty::ReBound(_, arg_br) = r.kind()
                            && arg_br.var == br.var
                        {
                            outlived_regions.push(identity_arg_idx);
                        }
                    }
                    ty::GenericArgKind::Type(_) | ty::GenericArgKind::Const(_) => {
                        // A bound var inside a type or const arg (e.g.
                        // `for<'a> <F as FnOnce<(&'a mut i32,)>>::Output: 'a`)
                        // can't be reasoned about at the identity-param level,
                        // so conservatively treat the clause as giving no
                        // restriction at all.
                        if clause_arg.has_escaping_bound_vars() {
                            return no_restriction();
                        }
                    }
                }
            }
            if outlived_regions.is_empty() {
                // The bound var doesn't appear in the args at all, so the clause
                // requires the underlying type to outlive *every* region, which
                // is equivalent to a `'static` bound.
                return DenseBitSet::new_empty(clause_identity_args.len());
            }

            // The underlying type can capture any arg that's known to outlive one
            // of the bound var's positions (they're all instantiated to the same
            // region at any use site this clause applies to).
            let args_known_to_outlive = tcx.live_args_for_alias_params(alias_def_id);
            tracing::debug!(?outlived_regions, ?args_known_to_outlive);
            let mut capturable_args = DenseBitSet::new_empty(clause_identity_args.len());
            for &outlived_arg_idx in &outlived_regions {
                let (_, outliving_args) = args_known_to_outlive
                    .iter()
                    .find(|(arg_idx, _)| *arg_idx == outlived_arg_idx)
                    .unwrap();
                capturable_args.union(outliving_args);
            }
            capturable_args
        }
        // A free region (e.g. `for<a> T::Assoc<'a, 'x>: 'x`, where `'x` is free).
        // This is effectively the same as `for<'a, 'b> T::Assoc<'a, 'b>: 'b`,
        // but that only is sound if we either know that the second substituted
        // lifetime equals `'x` or if we *constrain* that lifetime to be `'x`.
        //
        // In either case, something like this doesn't work today:
        // ```ignore (illustrative)
        //  fn bar<'a, 'b>(a: &'a mut (), b: &'b ()) -> <Foo as MyTrait>::Assoc<'a, 'b> { b }
        //  fn foo<'x>()
        //  where
        //      for<'h> <Foo as MyTrait>::Assoc<'h, 'x>: 'x,
        //  {
        //      let a = &mut ();
        //      let b: &'x () = &();
        //      let val1 = rpit(a, b);
        //      let val2 = rpit(a, b);
        //      drop(val1);
        //      drop(val32);
        //  }
        // ```
        // So, we conservatively treat this as giving no restriction on which args can be captured.
        ty::ReEarlyParam(..) => no_restriction(),
        // Don't know that we actually hit this (maybe `ReError`), go ahead and be conservative.
        _ => no_restriction(),
    }
}

/// Visits free regions in the type that are relevant for liveness computation.
/// These regions are passed to `OP`.
///
/// Specifically, we visit all of the regions of types recursively, except if
/// the type is an alias, we look at the outlives bounds in the param-env and
/// the alias's item bounds. Each such bound restricts which of the alias's
/// args the underlying type could have captured, so only those (capturable)
/// args are visited. If there are no applicable bounds, we walk through the
/// alias's (non-bivariant) args structurally.
pub struct FreeRegionsVisitor<'tcx, OP: FnMut(ty::Region<'tcx>)> {
    pub tcx: TyCtxt<'tcx>,
    pub param_env: ty::ParamEnv<'tcx>,
    /// The current set of aliases being visited (to avoid cycles)
    pub stack: SmallVec<[DefId; 4]>,
    /// The full set of aliases that have been visited (to avoid repeated work)
    pub visited: FxHashSet<(DefId, ty::GenericArgs<'tcx>)>,
    pub op: OP,
}

impl<'tcx, OP> TypeVisitor<TyCtxt<'tcx>> for FreeRegionsVisitor<'tcx, OP>
where
    OP: FnMut(ty::Region<'tcx>),
{
    fn visit_region(&mut self, r: ty::Region<'tcx>) {
        match r.kind() {
            // ignore bound regions, keep visiting
            ty::ReBound(_, _) => {}
            _ => (self.op)(r),
        }
    }

    #[tracing::instrument(skip(self), level = "debug")]
    fn visit_ty(&mut self, ty: Ty<'tcx>) {
        // We're only interested in types involving regions
        if !ty.flags().intersects(ty::TypeFlags::HAS_FREE_REGIONS) {
            return;
        }

        match ty.kind() {
            // We can prove that an alias is live two ways:
            // 1. All the components are live.
            // 2. There is a known outlives bound or where-clause, and that
            //    region is live.
            //
            // We search through the item bounds and where clauses for
            // either `'static` or a unique outlives region, and if one is
            // found, we just need to prove that that region is still live.
            // If one is not found, then we continue to walk through the alias.
            ty::Alias(_, ty::AliasTy { kind, args, .. }) => {
                let tcx = self.tcx;
                let param_env = self.param_env;

                // For aliases other than opaques, we have to consider two
                // sources of information to identity potentially-live args:
                // - Bounds on alias item itself
                // - Outlives clauses on the current function that apply to the alias
                //
                // Each source of information *restricts* the set of potentially-live
                // args independently: only the args that can be live for *every*
                // source of information can be actually live, so we take the intersection.
                let def_id = match kind {
                    ty::AliasTyKind::Projection { def_id }
                    | ty::AliasTyKind::Inherent { def_id }
                    | ty::AliasTyKind::Opaque { def_id }
                    | ty::AliasTyKind::Free { def_id } => def_id,
                };

                // If we've seen this exact alias already (even if not in a cycle),
                // then we don't need to visit it again.
                // Importantly, we key on `(def_id, args)` rather than `ty`,
                // because we can get cycles that different in rigidness.
                if !self.visited.insert((def_id, args)) {
                    return;
                }

                // A cycle with different arguments provides no safe restriction.
                if self.stack.contains(&def_id) {
                    tcx.for_each_free_region(&args, |outer_r| self.visit_region(outer_r));
                    return;
                }
                self.stack.push(def_id);

                let mut capturable = param_env
                    .caller_bounds()
                    .non_trait_clauses()
                    .iter()
                    .filter_map(|clause| clause.as_type_outlives_clause())
                    .map(|outlives| {
                        // Just treat these as rigid, because we care about syntactic equality
                        live_args_for_outlives_clause(
                            tcx,
                            def_id,
                            ty::set_aliases_to_rigid(tcx, ty),
                            ty::set_aliases_to_rigid(tcx, outlives),
                        )
                    })
                    .reduce(|mut capturable, live_args| {
                        capturable.intersect(&live_args);
                        capturable
                    });

                let from_bounds = tcx.live_args_for_alias_from_outlives_bounds(kind);
                let capturable = if let Some(capturable) = capturable.as_mut() {
                    capturable.intersect(from_bounds);
                    &*capturable
                } else {
                    &from_bounds
                };

                tracing::debug!(?capturable);

                // Skip lifetime parameters that are not captured, since they do
                // not need to be live.
                for idx in capturable.iter() {
                    args[idx as usize].visit_with(self);
                }

                // This causes us to recurse into the args of alias bounds like
                // `impl Captures<'a>` and `type Alias: Capture<a'>` and treat
                // them as live.
                for clause in tcx.item_bounds(def_id).instantiate(tcx, args).skip_norm_wip() {
                    match clause.kind().skip_binder() {
                        ty::ClauseKind::Trait(trait_clause) => {
                            trait_clause.trait_ref.args.as_slice()[1..].visit_with(self);
                        }
                        ty::ClauseKind::Projection(proj_clause) => {
                            proj_clause.projection_term.args.as_slice()[1..].visit_with(self);
                            proj_clause.term.visit_with(self);
                        }
                        _ => {}
                    }
                }

                self.stack.pop();
            }

            _ => ty.super_visit_with(self),
        }
    }
}
