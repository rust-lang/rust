use itertools::Itertools;
use rustc_data_structures::fx::FxIndexMap;
use rustc_data_structures::transitive_relation::TransitiveRelationBuilder;
use rustc_hir as hir;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, GenericArg, GenericArgKind, Ty, TyCtxt, fold_regions};
use rustc_span::Span;
use tracing::debug;

use super::explicit::ExplicitClausesMap;
use super::utils::*;

/// Infer outlives-clauses for the items in the local crate.
pub(super) fn infer_clauses(
    tcx: TyCtxt<'_>,
) -> FxIndexMap<DefId, ty::EarlyBinder<'_, RequiredClauses<'_>>> {
    debug!("infer_clauses");

    let mut explicit_map = ExplicitClausesMap::new();

    let mut global_inferred_outlives = FxIndexMap::default();

    // If new clauses were added then we need to re-calculate
    // all crates since there could be new implied clauses.
    for i in 0.. {
        let mut clauses_added = vec![];

        // Visit all the crates and infer clauses
        for id in tcx.hir_free_items() {
            let item_did = id.owner_id;

            debug!("InferVisitor::visit_item(item={:?})", item_did);

            let mut item_required_clauses = RequiredClauses::default();
            match tcx.def_kind(item_did) {
                DefKind::Union | DefKind::Enum | DefKind::Struct => {
                    let adt_def = tcx.adt_def(item_did.to_def_id());

                    // Iterate over all fields in item_did
                    for field_def in adt_def.all_fields() {
                        // Calculating the clause requirements necessary
                        // for item_did.
                        //
                        // For field of type &'a T (reference) or Adt
                        // (struct/enum/union) there will be outlive
                        // requirements for adt_def.
                        let field_ty =
                            tcx.type_of(field_def.did).instantiate_identity().skip_norm_wip();
                        let field_span = tcx.def_span(field_def.did);
                        insert_required_clauses_to_be_wf(
                            tcx,
                            field_ty,
                            field_span,
                            &global_inferred_outlives,
                            &mut item_required_clauses,
                            &mut explicit_map,
                        );
                    }
                }

                DefKind::TyAlias if tcx.type_alias_is_checked(item_did) => {
                    insert_required_clauses_to_be_wf(
                        tcx,
                        tcx.type_of(item_did).instantiate_identity().skip_norm_wip(),
                        tcx.def_span(item_did),
                        &global_inferred_outlives,
                        &mut item_required_clauses,
                        &mut explicit_map,
                    );
                }

                _ => {}
            };

            // If new clauses were added (`local_clause_map` has more
            // clauses than the `global_inferred_outlives`), the new clauses
            // might result in implied clauses for their parent types.
            // Therefore mark `clauses_added` as true and which will ensure
            // we walk the crates again and re-calculate clauses for all
            // items.
            let item_clauses_len: usize = global_inferred_outlives
                .get(&item_did.to_def_id())
                .map_or(0, |c| c.as_ref().skip_binder().len());
            if item_required_clauses.len() > item_clauses_len {
                clauses_added.push(item_did);
                global_inferred_outlives.insert(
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

            let mut item_required_clauses = RequiredClauses::default();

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
                insert_required_clauses_to_be_wf(
                    tcx,
                    ty,
                    span,
                    &global_inferred_outlives,
                    &mut item_required_clauses,
                    &mut explicit_map,
                );
            }

            // Then add all the explicit clauses of the parent generics.
            let mut parent = tcx.generics_of(def_id).parent;
            while let Some(parent_def_id) = parent {
                let generics = tcx.generics_of(parent_def_id);
                let args = identity_args.truncate_to(tcx, generics);
                let clauses = explicit_map.explicit_clauses_of(tcx, parent_def_id);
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
            let mut captured_item_required_clauses = RequiredClauses::default();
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
                    match *ty.kind() {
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

            let item_clauses_len = global_inferred_outlives
                .get(&def_id.to_def_id())
                .map_or(0, |c| c.as_ref().skip_binder().len());
            if captured_item_required_clauses.len() > item_clauses_len {
                clauses_added.push(rustc_hir::OwnerId { def_id });
                global_inferred_outlives.insert(
                    def_id.to_def_id(),
                    ty::EarlyBinder::bind_iter(captured_item_required_clauses),
                );
            }
        }

        if clauses_added.is_empty() {
            // We've reached a fixed point.
            break;
        } else if !tcx.recursion_limit().value_within_limit(i) {
            let msg = if let &[id] = &clauses_added[..] {
                format!("overflow computing implied lifetime bounds for `{}`", tcx.def_path_str(id),)
            } else {
                "overflow computing implied lifetime bounds".to_string()
            };
            tcx.dcx().span_fatal(
                clauses_added.iter().map(|id| tcx.def_span(*id)).collect::<Vec<_>>(),
                msg,
            );
        }
    }

    global_inferred_outlives
}

fn insert_required_clauses_to_be_wf<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    span: Span,
    global_inferred_outlives: &FxIndexMap<DefId, ty::EarlyBinder<'tcx, RequiredClauses<'tcx>>>,
    required_clauses: &mut RequiredClauses<'tcx>,
    explicit_map: &mut ExplicitClausesMap<'tcx>,
) {
    for arg in ty.walk() {
        let leaf_ty = match arg.kind() {
            GenericArgKind::Type(ty) => ty,

            // No clauses from lifetimes or constants, except potentially
            // constants' types, but `walk` will get to them as well.
            GenericArgKind::Lifetime(_) | GenericArgKind::Const(_) => continue,
        };

        match *leaf_ty.kind() {
            ty::Ref(region, rty, _) => {
                // The type is `&'a T` which means that we will have
                // a clause requirement of `T: 'a` (`T` outlives `'a`).
                //
                // We also want to calculate potential clauses for the `T`.
                debug!("Ref");
                insert_outlives_clause(tcx, rty.into(), region, span, required_clauses);
            }

            ty::Adt(def, args) => {
                // For ADTs (structs/enums/unions), we check inferred and explicit clauses.
                debug!("Adt");
                check_inferred_clauses(
                    tcx,
                    def.did(),
                    args,
                    global_inferred_outlives,
                    required_clauses,
                );
                check_explicit_clauses(
                    tcx,
                    def.did(),
                    args.as_slice(),
                    required_clauses,
                    explicit_map,
                    IgnoreClausesReferencingSelf::No,
                );
            }

            ty::Alias(_, ty::AliasTy { kind: ty::Free { def_id }, args, .. }) => {
                // This corresponds to a type like `Type<'a, T>`.
                // We check inferred and explicit clauses.
                debug!("Free");
                check_inferred_clauses(
                    tcx,
                    def_id,
                    args,
                    global_inferred_outlives,
                    required_clauses,
                );
                check_explicit_clauses(
                    tcx,
                    def_id,
                    args.as_slice(),
                    required_clauses,
                    explicit_map,
                    IgnoreClausesReferencingSelf::No,
                );
            }

            ty::Dynamic(obj, ..) => {
                // This corresponds to `dyn Trait<..>`. In this case, we should
                // use the explicit clauses as well.
                debug!("Dynamic");
                if let Some(trait_ref) = obj.principal() {
                    let args = trait_ref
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
                        trait_ref.def_id(),
                        args.as_slice(),
                        required_clauses,
                        explicit_map,
                        IgnoreClausesReferencingSelf::Yes,
                    );
                }
            }

            ty::Alias(_, ty::AliasTy { kind: ty::Projection { def_id }, args, .. }) => {
                // This corresponds to a type like `<() as Trait<'a, T>>::Type`.
                // We only use the explicit clauses of the trait but
                // not the ones of the associated type itself.
                debug!("Projection");
                check_explicit_clauses(
                    tcx,
                    tcx.parent(def_id),
                    args.as_slice(),
                    required_clauses,
                    explicit_map,
                    IgnoreClausesReferencingSelf::No,
                );
                if let Some(ty::ImplTraitInTraitData::Trait { opaque_def_id, .. }) =
                    tcx.opt_rpitit_info(def_id)
                {
                    check_inferred_clauses(
                        tcx,
                        opaque_def_id,
                        args,
                        global_inferred_outlives,
                        required_clauses,
                    );
                }
            }

            ty::Alias(_, ty::AliasTy { kind: ty::Opaque { def_id }, args, .. }) => {
                check_inferred_clauses(
                    tcx,
                    def_id,
                    args,
                    global_inferred_outlives,
                    required_clauses,
                );
            }

            // FIXME(inherent_associated_types): Use the explicit clauses from the parent impl.
            ty::Alias(_, ty::AliasTy { kind: ty::Inherent { .. }, .. }) => {}

            _ => {}
        }
    }
}

/// Check the explicit clauses declared on the type.
///
/// ### Example
///
/// ```ignore (illustrative)
/// struct Outer<'a, T> {
///     field: Inner<T>,
/// }
///
/// struct Inner<U> where U: 'static, U: Outer {
///     // ...
/// }
/// ```
/// Here, we should fetch the explicit clauses, which
/// will give us `U: 'static` and `U: Outer`. The latter we
/// can ignore, but we will want to process `U: 'static`,
/// applying the instantiation as above.
#[tracing::instrument(level = "debug", skip(tcx))]
fn check_explicit_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    args: &[GenericArg<'tcx>],
    required_clauses: &mut RequiredClauses<'tcx>,
    explicit_map: &mut ExplicitClausesMap<'tcx>,
    ignore_clauses_refing_self: IgnoreClausesReferencingSelf,
) {
    let explicit_clauses = explicit_map.explicit_clauses_of(tcx, def_id);

    for (&clause @ ty::OutlivesClause(arg, _), &span) in explicit_clauses.as_ref().skip_binder() {
        debug!(?clause);

        if let IgnoreClausesReferencingSelf::Yes = ignore_clauses_refing_self
            && arg.walk().any(|arg| arg == tcx.types.self_param.into())
        {
            debug!("ignoring clause since it references `Self`");
            continue;
        }

        let clause @ ty::OutlivesClause(arg, region) =
            explicit_clauses.rebind(clause).instantiate(tcx, args).skip_norm_wip();
        debug!(?clause);

        insert_outlives_clause(tcx, arg, region, span, required_clauses);
    }
}

#[derive(Debug)]
enum IgnoreClausesReferencingSelf {
    Yes,
    No,
}

/// Check the inferred clauses of the type.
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
/// Here, when processing the type of field `outer`, we would request the
/// set of implicit clauses computed for `Inner` thus far. This will
/// initially come back empty, but in next round we will get `U: 'b`.
/// We then apply the instantiation `['b => 'a, U => T]` and thus get the
/// requirement that `T: 'a` holds for `Outer`.
fn check_inferred_clauses<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    global_inferred_outlives: &FxIndexMap<DefId, ty::EarlyBinder<'tcx, RequiredClauses<'tcx>>>,
    required_clauses: &mut RequiredClauses<'tcx>,
) {
    // Load the current set of inferred and explicit clauses from `global_inferred_outlives`
    // and filter the ones that are `TypeOutlives`.

    let Some(clauses) = global_inferred_outlives.get(&def_id) else {
        return;
    };

    for (&clause, &span) in clauses.as_ref().skip_binder() {
        // `clause` is `U: 'b` in the example above.
        // So apply the instantiation to get `T: 'a`.
        let ty::OutlivesClause(arg, region) =
            clauses.rebind(clause).instantiate(tcx, args).skip_norm_wip();
        insert_outlives_clause(tcx, arg, region, span, required_clauses);
    }
}
