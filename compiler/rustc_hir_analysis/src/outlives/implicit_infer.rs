use itertools::Itertools;
use rustc_data_structures::fx::FxIndexMap;
use rustc_data_structures::transitive_relation::TransitiveRelationBuilder;
use rustc_hir as hir;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, GenericArg, GenericArgKind, Ty, TyCtxt, fold_regions};
use rustc_span::Span;
use tracing::debug;

use super::explicit::CrateExplicitOutlivesClauses;
use super::utils::*;

/// Infer outlives-clauses for the items in the local crate.
#[tracing::instrument(level = "debug", skip_all)]
pub(super) fn infer_outlives_clauses(tcx: TyCtxt<'_>) -> CrateOutlivesClauses<'_> {
    let mut crate_explicit_clauses = CrateExplicitOutlivesClauses::default();
    let mut crate_inferred_clauses = CrateOutlivesClauses::default();

    for i in 0.. {
        // Whenever new clauses get added we need to re-calculate the set of
        // clauses for all items since there could be new implied clauses.
        let mut items_with_added_clauses = vec![];

        // Visit all free items in the local crate and infer outlives-clauses.
        // We simply don't consider other kinds of items at the time of writing.
        for id in tcx.hir_free_items() {
            let item_did = id.owner_id;
            debug!(?item_did);

            let mut item_required_clauses = OutlivesClauses::default();
            match tcx.def_kind(item_did) {
                DefKind::Union | DefKind::Enum | DefKind::Struct => {
                    let adt_def = tcx.adt_def(item_did.to_def_id());

                    for field_def in adt_def.all_fields() {
                        let ty = tcx.type_of(field_def.did).instantiate_identity().skip_norm_wip();
                        insert_required_outlives_clauses_to_be_wf(
                            tcx,
                            ty.into(),
                            tcx.def_span(field_def.did),
                            &mut item_required_clauses,
                            &crate_inferred_clauses,
                            &mut crate_explicit_clauses,
                        );
                    }
                }
                DefKind::TyAlias if tcx.type_alias_is_checked(item_did) => {
                    let ty = tcx.type_of(item_did).instantiate_identity().skip_norm_wip();
                    insert_required_outlives_clauses_to_be_wf(
                        tcx,
                        ty.into(),
                        tcx.def_span(item_did),
                        &mut item_required_clauses,
                        &crate_inferred_clauses,
                        &mut crate_explicit_clauses,
                    );
                }
                // HACK(generic_const_items): We have to explicitly disqualify const items that do
                // not have any parameters to break certain query cycles that would otherwise occur
                // when `typeck`'ing const items which we would only do if its type signature was
                // ill-formed due to it missing or containing inferred types `_`.
                //
                // This is correct as we only ever imply outlives-predicates where the outlived
                // region is early-bound ... for which the item must have generic parameters.
                DefKind::Const if !tcx.generics_of(item_did).is_empty() => {
                    let span = tcx.def_span(item_did);

                    insert_required_outlives_clauses_to_be_wf(
                        tcx,
                        tcx.type_of(item_did).instantiate_identity().skip_norm_wip().into(),
                        span,
                        &mut item_required_clauses,
                        &crate_inferred_clauses,
                        &mut crate_explicit_clauses,
                    );

                    if let Some(ct) = tcx.const_of_item(item_did) {
                        insert_required_outlives_clauses_to_be_wf(
                            tcx,
                            ct.instantiate_identity().skip_norm_wip().into(),
                            span,
                            &mut item_required_clauses,
                            &crate_inferred_clauses,
                            &mut crate_explicit_clauses,
                        );
                    }
                }
                _ => {}
            };

            // If there are more required clauses than inferred ones, it means new clauses were
            // added which might result in implied clauses for their overarching types.
            // Register the item to ensure we visit all items again and re-calculate clauses.
            let item_inferred_clauses: usize = crate_inferred_clauses
                .get(&item_did.to_def_id())
                .map_or(0, |c| c.as_ref().skip_binder().len());
            if item_required_clauses.len() > item_inferred_clauses {
                items_with_added_clauses.push(item_did);
                crate_inferred_clauses.insert(
                    item_did.to_def_id(),
                    ty::EarlyBinder::bind_iter(item_required_clauses),
                );
            }
        }

        for def_id in tcx.hir_crate_items(()).opaques() {
            // We need to calculate opaque type implied bounds "globally" because
            // when we have a function like
            // `fn foo<'a, 'b>(&'a &'b ()) -> impl Trait<'a, 'b> {}`, the opaque
            // `impl Trait<'a, 'b>` is in `assumed_wf_types` itself so we need
            // to be careful of cycles.
            //
            // What is even more interesting, is that we can actually have
            // implied bounds on the function that can't be transferred to the
            // opaque directly (because a lifetimes is not captured), but still
            // need to be considered for the implied bounds on the opaque (e.g.
            // `'a: 'b` and `'b: 'c` together imply `'a: 'c` even if `'b` is not
            // captured).

            // We need to map parent args to the opaque, so first build that.
            let identity_args = ty::GenericArgs::identity_for_item(tcx, def_id);
            let mut region_map = FxIndexMap::default();
            for param in &tcx.generics_of(def_id).own_params {
                if matches!(param.kind, ty::GenericParamDefKind::Lifetime) {
                    region_map.insert(
                        tcx.map_opaque_lifetime_to_parent_lifetime(param.def_id.expect_local()),
                        identity_args[param.index as usize].expect_region(),
                    );
                }
            }

            let mut item_required_clauses = OutlivesClauses::default();

            // Add the clauses from assumed_wf_types of the parent.
            let parent = match tcx.opaque_ty_origin(def_id) {
                hir::OpaqueTyOrigin::FnReturn { parent, .. }
                | hir::OpaqueTyOrigin::AsyncFn { parent, .. }
                | hir::OpaqueTyOrigin::TyAlias { parent, .. } => parent.expect_local(),
            };
            let assumed_wf_types = tcx.assumed_wf_types(parent).iter().map(|&(ty, span)| {
                (
                    fold_regions(tcx, ty, |region, _| {
                        region_map.get(&region).copied().unwrap_or(region)
                    }),
                    span,
                )
            });
            for (ty, span) in assumed_wf_types {
                insert_required_outlives_clauses_to_be_wf(
                    tcx,
                    ty.into(),
                    span,
                    &mut item_required_clauses,
                    &crate_inferred_clauses,
                    &mut crate_explicit_clauses,
                );
            }

            // Then add all the explicit clauses of the parent generics.
            let mut parent = tcx.generics_of(def_id).parent;
            while let Some(parent_def_id) = parent {
                let generics = tcx.generics_of(parent_def_id);
                let args = identity_args.truncate_to(tcx, generics);
                let clauses =
                    crate_explicit_clauses.explicit_outlives_clauses_of(tcx, parent_def_id);
                for (&clause, &span) in clauses.as_ref().skip_binder() {
                    let clause = clauses.rebind(clause).instantiate(tcx, args).skip_norm_wip();
                    let clause = fold_regions(tcx, clause, |region, _| {
                        region_map.get(&region).copied().unwrap_or(region)
                    });
                    insert_outlives_clause(
                        tcx,
                        clause.0,
                        clause.1,
                        span,
                        &mut item_required_clauses,
                    );
                }
                parent = generics.parent;
            }

            // We then need to build the transitive relations.
            let mut relation = TransitiveRelationBuilder::default();
            for ty::OutlivesClause(arg, region) in item_required_clauses.keys() {
                relation.add(*arg, (*region).into());
            }
            let relation = relation.freeze();
            let mut captured_item_required_clauses = OutlivesClauses::default();
            // We check for all args known to outlive *some region*...
            for &sup in relation.elements() {
                // HACK: If the current alias itself is a GAT from an RPITIT and
                // is in the sup type, then we don't add any implied bounds for
                // this. Imagine we have a trait like:
                //
                // ```rust,ignore (illustrative)
                // pub trait Iced {
                //     fn get<'a>(&'a self) -> &'a impl Sized;
                // }
                // ```
                //
                // Naively, when we lower to the GAT, we may want to include
                // `where Self: 'a, <Self as Iced>::Gat<'a>: 'a` (since both are
                // implied bounds on `get`). That itself is a recursive cycle
                // during normalization.
                //
                // I'm not adding a more principled solution here, because I
                // think this actually quite an in-depth design decision, and
                // these bounds can't be used to add extra hidden types in the
                // opaque.
                if sup.walk().any(|arg| {
                    let Some(ty) = arg.as_type() else { return false };
                    match ty.kind() {
                        ty::Alias(
                            _,
                            ty::AliasTy { kind: ty::Projection { def_id: assoc }, .. },
                        ) => {
                            matches!(
                                tcx.opt_rpitit_info(assoc),
                                Some(ty::ImplTraitInTraitData::Trait { opaque_def_id, .. })
                                    if opaque_def_id == def_id.to_def_id()
                            )
                        }
                        _ => false,
                    }
                }) {
                    continue;
                }
                // ...which captured regions it is known to outlive
                for sub in identity_args.iter().filter_map(GenericArg::as_region) {
                    // If the sup and sup args are the same, or the outlives
                    // relationship doesn't hold, nothing to do
                    if sup == sub.into() || !relation.contains(sup, sub.into()) {
                        continue;
                    }
                    // If the sup GenericArg contains only captured args...
                    let sup_captured = sup
                        .walk()
                        .filter_map(ty::GenericArg::as_region)
                        .all(|r| r.is_static() || region_map.values().contains(&r));
                    // ...and the sub region is captured...
                    let sub_captured = region_map.values().contains(&sub);
                    if sup_captured && sub_captured {
                        // ...then this is an an implied bound on the opaque
                        captured_item_required_clauses
                            .entry(ty::OutlivesClause(sup, sub))
                            .or_insert(tcx.def_span(def_id));
                    }
                }
            }

            let item_clauses_len = crate_inferred_clauses
                .get(&def_id.to_def_id())
                .map_or(0, |c| c.as_ref().skip_binder().len());
            if captured_item_required_clauses.len() > item_clauses_len {
                items_with_added_clauses.push(rustc_hir::OwnerId { def_id });
                crate_inferred_clauses.insert(
                    def_id.to_def_id(),
                    ty::EarlyBinder::bind_iter(captured_item_required_clauses),
                );
            }
        }

        if items_with_added_clauses.is_empty() {
            // We've reached a fixed point.
            break;
        }

        if !tcx.recursion_limit().value_within_limit(i) {
            let msg = if let &[id] = &items_with_added_clauses[..] {
                format!("overflow computing implied lifetime bounds for `{}`", tcx.def_path_str(id),)
            } else {
                "overflow computing implied lifetime bounds".to_string()
            };
            tcx.dcx().span_fatal(
                items_with_added_clauses.iter().map(|id| tcx.def_span(*id)).collect::<Vec<_>>(),
                msg,
            );
        }
    }

    crate_inferred_clauses
}

fn insert_required_outlives_clauses_to_be_wf<'tcx>(
    tcx: TyCtxt<'tcx>,
    arg: ty::GenericArg<'tcx>,
    span: Span,
    required_clauses: &mut OutlivesClauses<'tcx>,
    crate_inferred_clauses: &CrateOutlivesClauses<'tcx>,
    crate_explicit_clauses: &mut CrateExplicitOutlivesClauses<'tcx>,
) {
    for arg in arg.walk() {
        match arg.kind() {
            GenericArgKind::Lifetime(_) => {}
            GenericArgKind::Type(ty) => check_leaf_ty(
                tcx,
                ty,
                span,
                required_clauses,
                crate_inferred_clauses,
                crate_explicit_clauses,
            ),
            GenericArgKind::Const(ct) => check_leaf_ct(
                tcx,
                ct,
                required_clauses,
                crate_inferred_clauses,
                crate_explicit_clauses,
            ),
        }
    }
}

fn check_leaf_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    leaf_ty: Ty<'tcx>,
    span: Span,
    required_clauses: &mut OutlivesClauses<'tcx>,
    crate_inferred_clauses: &CrateOutlivesClauses<'tcx>,
    crate_explicit_clauses: &mut CrateExplicitOutlivesClauses<'tcx>,
) {
    match leaf_ty.kind() {
        ty::Ref(region, rty, _) => {
            // The type `&'a T` inherently has the requirement `T: 'a`.
            insert_outlives_clause(tcx, rty.into(), region, span, required_clauses);
        }
        ty::Adt(def, args) => {
            check_inferred_clauses(tcx, def.did(), args, crate_inferred_clauses, required_clauses);
            check_explicit_clauses(
                tcx,
                def.did(),
                args.as_slice(),
                required_clauses,
                crate_explicit_clauses,
                IgnoreClausesReferencingSelf::No,
            );
        }
        ty::Dynamic(obj, ..) if let Some(principal_trait_ref) = obj.principal() => {
            let args = principal_trait_ref
                .with_self_ty(tcx, tcx.types.trait_object_dummy_self)
                .skip_binder()
                .args;
            // We skip clauses that reference the `Self` type parameter since we don't
            // want to leak the dummy Self to the clauses map.
            //
            // While filtering out bounds like `Self: 'a` as in `trait Trait<'a, T>: 'a {}`
            // doesn't matter since they can't affect the lifetime / type parameters anyway,
            // for bounds like `Self::AssocTy: 'b` which we of course currently also ignore
            // (see also #54467) it might conceivably be better to extract the binding
            // `AssocTy = U` from the trait object type (which must exist) and thus infer
            // an outlives requirement that `U: 'b`.
            check_explicit_clauses(
                tcx,
                principal_trait_ref.def_id(),
                args.as_slice(),
                required_clauses,
                crate_explicit_clauses,
                IgnoreClausesReferencingSelf::Yes,
            );
        }
        ty::Alias(_, ty::AliasTy { kind: ty::Free { def_id }, args, .. }) => {
            check_inferred_clauses(tcx, def_id, args, crate_inferred_clauses, required_clauses);
            check_explicit_clauses(
                tcx,
                def_id,
                args.as_slice(),
                required_clauses,
                crate_explicit_clauses,
                IgnoreClausesReferencingSelf::No,
            );
        }
        ty::Alias(_, ty::AliasTy { kind: ty::Projection { def_id }, args, .. }) => {
            // We only use the explicit clauses of the trait but not the ones of the associated
            // type itself. FIXME(#141692): Ideally we would consider them, too, though.
            //
            // E.g., for `<() as Trait<'b, U>>::Type` we will infer `U: 'b` (modulo component
            // splitting) given `trait Trait<'a, T: 'a> { type Type; }` if `'b` is early-bound.
            check_explicit_clauses(
                tcx,
                tcx.parent(def_id),
                args.as_slice(),
                required_clauses,
                crate_explicit_clauses,
                IgnoreClausesReferencingSelf::No,
            );
            if let Some(ty::ImplTraitInTraitData::Trait { opaque_def_id, .. }) =
                tcx.opt_rpitit_info(def_id)
            {
                check_inferred_clauses(
                    tcx,
                    opaque_def_id,
                    args,
                    crate_inferred_clauses,
                    required_clauses,
                );
            }
        }
        ty::Alias(_, ty::AliasTy { kind: ty::Opaque { def_id }, args, .. }) => {
            check_inferred_clauses(tcx, def_id, args, crate_inferred_clauses, required_clauses);
        }
        // FIXME(inherent_associated_types): Use the explicit clauses from the parent impl.
        ty::Alias(_, ty::AliasTy { kind: ty::Inherent { .. }, .. }) => {}
        _ => {}
    }
}

fn check_leaf_ct<'tcx>(
    tcx: TyCtxt<'tcx>,
    leaf_ct: ty::Const<'tcx>,
    required_clauses: &mut OutlivesClauses<'tcx>,
    crate_inferred_clauses: &CrateOutlivesClauses<'tcx>,
    crate_explicit_clauses: &mut CrateExplicitOutlivesClauses<'tcx>,
) {
    // FIXME(mgca): Eventually infer bounds from struct literals if feasible? So `ConstKind::Value`
    //              (which we know is unnormalized at this point) where the corresponding `Ty` is an
    //              ADT to mirror the `Adt` case in `check_leaf_ty` above?

    match leaf_ct.kind() {
        ty::ConstKind::Alias(
            _,
            ty::AliasConst { kind: ty::AliasConstKind::Free { def_id }, args, .. },
        ) => {
            check_inferred_clauses(tcx, def_id, args, crate_inferred_clauses, required_clauses);
            check_explicit_clauses(
                tcx,
                def_id,
                args.as_slice(),
                required_clauses,
                crate_explicit_clauses,
                IgnoreClausesReferencingSelf::No,
            );
        }
        ty::ConstKind::Alias(
            _,
            ty::AliasConst { kind: ty::AliasConstKind::Projection { def_id }, args, .. },
        ) => {
            // This corresponds to a constant like `<() as Trait<'a, T>>::CONST`.
            // We only use the explicit clauses of the trait but not the ones of the associated item
            // itself. FIXME(#141692): Ideally we would consider them, too, though.
            check_explicit_clauses(
                tcx,
                tcx.parent(def_id),
                args.as_slice(),
                required_clauses,
                crate_explicit_clauses,
                IgnoreClausesReferencingSelf::No,
            );
        }
        _ => {}
    }
}

/// Check the explicit clauses declared on the item.
///
/// ### Example
///
/// ```ignore (illustrative)
/// struct Outer<'a, T> {
///     outer: Inner<'a, T>,
/// }
///
/// struct Inner<'b, U: Trait + 'b> {
///     inner: U,
///     _marker: &'b (),
/// }
/// ```
///
/// Here, when processing the type of field `outer`, namely ADT `Inner<'a, T>`, we fetch the set of
/// explicit clauses which gives us `U: Trait` and `U: 'b`. We ignore the former and instantiate
/// the latter using `['b => 'a, U => T]` to obtain the requirement that `T: 'a` holds which we then
/// insert into the set of `required_clauses` (which belongs to `Outer`).
#[tracing::instrument(level = "debug", skip(tcx))]
fn check_explicit_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    args: &[GenericArg<'tcx>],
    required_clauses: &mut OutlivesClauses<'tcx>,
    crate_explicit_clauses: &mut CrateExplicitOutlivesClauses<'tcx>,
    ignore_clauses_refing_self: IgnoreClausesReferencingSelf,
) {
    let explicit_clauses = crate_explicit_clauses.explicit_outlives_clauses_of(tcx, def_id);

    for (&clause @ ty::OutlivesClause(arg, _), &span) in explicit_clauses.as_ref().skip_binder() {
        if let IgnoreClausesReferencingSelf::Yes = ignore_clauses_refing_self
            && arg.walk().any(|arg| arg == tcx.types.self_param.into())
        {
            debug!("ignoring clause `{clause}` since it references `Self`");
            continue;
        }

        let ty::OutlivesClause(arg, region) =
            explicit_clauses.rebind(clause).instantiate(tcx, args).skip_norm_wip();
        insert_outlives_clause(tcx, arg, region, span, required_clauses);
    }
}

#[derive(Debug)]
enum IgnoreClausesReferencingSelf {
    Yes,
    No,
}

/// Check the inferred clauses of the item.
///
/// ### Example
///
/// ```ignore (illustrative)
/// struct Outer<'a, T> {
///     outer: Inner<'a, T>,
/// }
///
/// struct Inner<'b, U> {
///     inner: &'b U,
/// }
/// ```
///
/// Here, when processing the type of field `outer`, namely ADT `Inner<'a, T>`, we request the set
/// of implicit clauses computed for `Inner` thus far. Initially it comes back empty but in the next
/// round we get `U: 'b`. We then apply the instantiation `['b => 'a, U => T]` and thus get the
/// requirement that `T: 'a` holds which we then insert into the set of `required_clauses` (which
/// belongs to `Outer`).
fn check_inferred_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    crate_inferred_clauses: &CrateOutlivesClauses<'tcx>,
    required_clauses: &mut OutlivesClauses<'tcx>,
) {
    let Some(clauses) = crate_inferred_clauses.get(&def_id) else { return };

    for (&clause, &span) in clauses.as_ref().skip_binder() {
        let ty::OutlivesClause(arg, region) =
            clauses.rebind(clause).instantiate(tcx, args).skip_norm_wip();
        insert_outlives_clause(tcx, arg, region, span, required_clauses);
    }
}
