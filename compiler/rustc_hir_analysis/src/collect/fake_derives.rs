use rustc_attr_ir::LangItem;
use rustc_data_structures::fx::FxHashMap;
use rustc_hir as hir;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_hir::definitions::PerParentDisambiguatorState;
use rustc_middle::middle::resolve::{
    FakeDerive, FakeDeriveImpl, FakeDeriveMethod, FakeDeriveTrait,
};
use rustc_middle::ty::{self, Ty, TyCtxt, TypeVisitableExt, Upcast};

pub(super) fn generics_of(tcx: TyCtxt<'_>, id: LocalDefId) -> Option<ty::Generics> {
    let (source, parent) = match tcx.fake_derive(id)? {
        FakeDerive::Impl(data) => (data.adt.to_def_id(), None),
        FakeDerive::Method(method) => (method.trait_method_id, Some(method.impl_id.to_def_id())),
    };
    let source_generics = tcx.generics_of(source);
    let parent_count = parent.map_or(0, |parent| tcx.generics_of(parent).count());
    let mut own_params = source_generics.own_params.clone();
    let mut disambiguator = PerParentDisambiguatorState::new(id);
    for (i, param) in own_params.iter_mut().enumerate() {
        let span = if parent.is_some() { tcx.def_span(id) } else { tcx.def_span(param.def_id) };
        let kind = match param.kind {
            ty::GenericParamDefKind::Lifetime => DefKind::LifetimeParam,
            ty::GenericParamDefKind::Type { .. } => DefKind::TyParam,
            ty::GenericParamDefKind::Const { .. } => DefKind::ConstParam,
        };
        let feed = tcx.at(span).create_def(id, Some(param.name), kind, None, &mut disambiguator);
        feed.feed_hir();
        feed.generics_of(ty::Generics {
            parent: None,
            parent_count: 0,
            own_params: Vec::new(),
            param_def_id_to_index: FxHashMap::default(),
            has_self: false,
            has_arg_pos_consts: false,
            has_late_bound_regions: None,
        });
        feed.def_ident_span(Some(span));
        match &mut param.kind {
            ty::GenericParamDefKind::Lifetime => {}
            ty::GenericParamDefKind::Type { has_default, .. } => {
                *has_default = false;
            }
            ty::GenericParamDefKind::Const { has_default, .. } => {
                *has_default = false;
                feed.type_of(tcx.type_of(param.def_id));
            }
        }
        param.def_id = feed.def_id().to_def_id();
        param.index = (parent_count + i) as u32;
    }
    let param_def_id_to_index = own_params.iter().map(|p| (p.def_id, p.index)).collect();
    Some(ty::Generics {
        parent,
        parent_count,
        own_params,
        param_def_id_to_index,
        has_self: false,
        has_arg_pos_consts: source_generics.has_arg_pos_consts,
        has_late_bound_regions: source_generics.has_late_bound_regions.map(|_| tcx.def_span(id)),
    })
}

pub(crate) fn trait_ref<'tcx>(
    tcx: TyCtxt<'tcx>,
    trait_kind: FakeDeriveTrait,
    trait_id: DefId,
    self_ty: Ty<'tcx>,
) -> ty::TraitRef<'tcx> {
    let self_ty = self_ty.into();
    let trait_args = match trait_kind {
        // PartialEq and PartialOrd default Rhs to Self.
        FakeDeriveTrait::PartialEq | FakeDeriveTrait::PartialOrd => {
            tcx.mk_args(&[self_ty, self_ty])
        }
        _ => tcx.mk_args(&[self_ty]),
    };
    ty::TraitRef::new_from_args(tcx, trait_id, trait_args)
}

pub(super) fn impl_trait_header<'tcx>(
    tcx: TyCtxt<'tcx>,
    data: &FakeDeriveImpl,
) -> ty::ImplTraitHeader<'tcx> {
    let trait_ref = tcx
        .type_of(data.adt)
        .map_bound(|self_ty| trait_ref(tcx, data.trait_kind, data.trait_id, self_ty));
    ty::ImplTraitHeader {
        trait_ref,
        safety: if data.trait_kind == FakeDeriveTrait::TrivialClone {
            hir::Safety::Unsafe
        } else {
            hir::Safety::Safe
        },
        polarity: ty::ImplPolarity::Positive,
        constness: if data.is_const {
            hir::Constness::Const { always: false }
        } else {
            hir::Constness::NotConst
        },
    }
}

pub(super) fn method_sig<'tcx>(
    tcx: TyCtxt<'tcx>,
    id: LocalDefId,
    method: &FakeDeriveMethod,
) -> ty::EarlyBinder<'tcx, ty::PolyFnSig<'tcx>> {
    use FakeDeriveTrait::*;

    tcx.type_of(method.impl_id).map_bound(|self_ty| {
        let mut count = 0;
        let mut fresh_region = || {
            let var = ty::BoundVar::from_usize(count);
            count += 1;
            ty::Region::new_anon_bound(tcx, ty::INNERMOST, var)
        };
        let mut self_ref = || Ty::new_imm_ref(tcx, fresh_region(), self_ty);
        let mut comparison = |output| tcx.mk_fn_sig_safe_rust_abi([self_ref(), self_ref()], output);
        let sig = match method.trait_kind {
            Default => tcx.mk_fn_sig_safe_rust_abi([], self_ty),
            Clone => tcx.mk_fn_sig_safe_rust_abi([self_ref()], self_ty),
            PartialEq => comparison(tcx.types.bool),
            Ord => comparison(tcx.ty_ordering_enum(tcx.def_span(id))),
            PartialOrd => comparison(Ty::new_option(tcx, tcx.ty_ordering_enum(tcx.def_span(id)))),
            Debug => {
                let span = tcx.def_span(id);
                let formatter = tcx.require_lang_item(LangItem::Formatter, span);
                let result = tcx.require_lang_item(LangItem::FmtResult, span);
                let receiver = self_ref();
                let borrow = fresh_region();
                let formatter =
                    Ty::new_adt(tcx, tcx.adt_def(formatter), tcx.mk_args(&[fresh_region().into()]));
                let f = Ty::new_mut_ref(tcx, borrow, formatter);
                tcx.mk_fn_sig_safe_rust_abi(
                    [receiver, f],
                    tcx.type_of(result).no_bound_vars().unwrap(),
                )
            }
            Hash => {
                let receiver = self_ref();
                let h = &tcx.generics_of(id).own_params[0];
                let state =
                    Ty::new_mut_ref(tcx, fresh_region(), Ty::new_param(tcx, h.index, h.name));
                tcx.mk_fn_sig_safe_rust_abi([receiver, state], tcx.types.unit)
            }
            Copy | TrivialClone | Eq | StructuralPartialEq => unreachable!(),
        };
        let region = ty::BoundVariableKind::Region(ty::BoundRegionKind::Anon);
        ty::Binder::bind_with_vars(
            sig,
            tcx.mk_bound_variable_kinds_from_iter(std::iter::repeat_n(region, count)),
        )
    })
}

fn derive_bounds<'tcx>(tcx: TyCtxt<'tcx>, data: &FakeDeriveImpl) -> Vec<ty::TraitRef<'tcx>> {
    use FakeDeriveTrait::*;

    let adt = tcx.adt_def(data.adt);
    let mut bounds = Vec::new();
    let kind = match data.trait_kind {
        Default if adt.is_enum() => return bounds,
        StructuralPartialEq => PartialEq,
        kind => kind,
    };
    let trait_id = tcx.require_lang_item(kind.lang_item(), tcx.def_span(data.adt));

    let mut add_bounds = |ty| bounds.push(trait_ref(tcx, kind, trait_id, ty));
    let args = ty::GenericArgs::identity_for_item(tcx, data.adt);
    if args.types().next().is_some() {
        for ty in args.types() {
            add_bounds(ty);
        }
        // A field such as Option<T::Item> also constrains T::Item.
        for field in adt.all_fields() {
            for arg in field.ty(tcx, args).skip_norm_wip().walk() {
                if let Some(ty) = arg.as_type()
                    && let ty::Alias(_, ty::AliasTy { kind: ty::Projection { .. }, args, .. }) =
                        ty.kind()
                    && matches!(args.type_at(0).kind(), ty::Param(_))
                    && !ty.has_escaping_bound_vars()
                {
                    add_bounds(ty);
                }
            }
        }
    }
    bounds
}

pub(super) fn explicit_clauses_of(
    tcx: TyCtxt<'_>,
    id: LocalDefId,
) -> Option<ty::GenericClauses<'_>> {
    Some(match tcx.fake_derive(id)? {
        FakeDerive::Impl(data) => {
            let span = tcx.def_span(id);
            let bounds = derive_bounds(tcx, data).into_iter().map(|tr| (tr.upcast(tcx), span));
            ty::GenericClauses {
                parent: None,
                clauses: tcx.arena.alloc_from_iter(
                    tcx.explicit_clauses_of(data.adt).clauses.iter().copied().chain(bounds),
                ),
            }
        }
        FakeDerive::Method(method) => {
            let clauses: &[_] = if method.trait_kind == FakeDeriveTrait::Hash {
                let span = tcx.def_span(id);
                let h = &tcx.generics_of(id).own_params[0];
                let ty = Ty::new_param(tcx, h.index, h.name);
                tcx.arena.alloc_from_iter([LangItem::Sized, LangItem::Hasher].map(|item| {
                    let bound = ty::TraitRef::new(tcx, tcx.require_lang_item(item, span), [ty]);
                    (bound.upcast(tcx), span)
                }))
            } else {
                &[]
            };
            ty::GenericClauses { parent: Some(method.impl_id.to_def_id()), clauses }
        }
    })
}

pub(super) fn const_conditions(tcx: TyCtxt<'_>, id: LocalDefId) -> Option<ty::ConstConditions<'_>> {
    Some(match tcx.fake_derive(id)? {
        FakeDerive::Impl(data) => {
            let span = tcx.def_span(id);
            ty::ConstConditions {
                parent: None,
                clauses: tcx.arena.alloc_from_iter(
                    derive_bounds(tcx, data).into_iter().map(|tr| (ty::Binder::dummy(tr), span)),
                ),
            }
        }
        FakeDerive::Method(method) => {
            ty::ConstConditions { parent: Some(method.impl_id.to_def_id()), clauses: &[] }
        }
    })
}
