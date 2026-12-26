use rustc_attr_ir::lang_items::LangItem;
use rustc_errors::ErrorGuaranteed;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_infer::infer::TyCtxtInferExt;
use rustc_middle::query::Providers;
use rustc_middle::traits::{BuiltinImplSource, CodegenObligationError};
use rustc_middle::ty::{
    self, ClosureKind, GenericArgs, Instance, PseudoCanonicalInput, Ty, TyCtxt, TypeVisitableExt,
    Unnormalized,
};
use rustc_span::{bug, sym};
use rustc_trait_selection::traits;
use tracing::debug;
use traits::translate_args;

fn resolve_instance_raw<'tcx>(
    tcx: TyCtxt<'tcx>,
    key: ty::PseudoCanonicalInput<'tcx, (DefId, GenericArgs<'tcx>)>,
) -> Result<Option<Instance<'tcx>>, ErrorGuaranteed> {
    let PseudoCanonicalInput { typing_env, value: (def_id, mut args) } = key;

    let result = if let Some(trait_def_id) = tcx.trait_of_assoc(def_id) {
        debug!(" => associated item, attempting to find impl in typing_env {:#?}", typing_env);
        resolve_associated_item(
            tcx,
            def_id,
            typing_env,
            trait_def_id,
            tcx.normalize_erasing_regions(typing_env, Unnormalized::new_wip(args)),
        )
    } else {
        let def = if tcx.intrinsic(def_id).is_some() {
            debug!(" => intrinsic");
            ty::InstanceKind::Intrinsic(def_id)
        } else if tcx.is_lang_item(def_id, LangItem::DropGlue) {
            let ty = args.type_at(0);

            let shim = if ty.needs_drop(tcx, typing_env) {
                debug!(" => nontrivial drop glue");
                // Dropping a wrapper type is the same thing as dropping the type that it wraps,
                // so use the drop glue of the wrapped type.
                let ty = peel_drop_glue_wrappers(tcx, typing_env, ty);
                args = tcx.mk_args(&[ty.into()]);
                match ty.kind() {
                    ty::Coroutine(coroutine_def_id, ..) => {
                        // FIXME: sync drop of coroutine with async drop (generate both versions?)
                        // Currently just ignored
                        if tcx.optimized_mir(coroutine_def_id).coroutine_drop_async().is_some() {
                            ty::ShimKind::DropGlue(def_id, None)
                        } else {
                            ty::ShimKind::DropGlue(def_id, Some(ty))
                        }
                    }
                    ty::Closure(..)
                    | ty::CoroutineClosure(..)
                    | ty::Tuple(..)
                    | ty::Adt(..)
                    | ty::Dynamic(..)
                    | ty::Array(..)
                    | ty::Slice(..)
                    | ty::UnsafeBinder(..) => ty::ShimKind::DropGlue(def_id, Some(ty)),
                    // Drop shims can only be built from ADTs.
                    _ => return Ok(None),
                }
            } else {
                debug!(" => trivial drop glue");
                ty::ShimKind::DropGlue(def_id, None)
            };
            ty::InstanceKind::Shim(shim)
        } else if tcx.is_lang_item(def_id, LangItem::AsyncDropInPlace) {
            let ty = args.type_at(0);

            if ty.needs_async_drop(tcx, typing_env) {
                match ty.kind() {
                    ty::Closure(..)
                    | ty::CoroutineClosure(..)
                    | ty::Coroutine(..)
                    | ty::Tuple(..)
                    | ty::Adt(..)
                    | ty::Dynamic(..)
                    | ty::Array(..)
                    | ty::Slice(..) => {}
                    // Async destructor ctor shims can only be built from ADTs.
                    _ => return Ok(None),
                }
                debug!(" => nontrivial async drop glue ctor");
                ty::InstanceKind::Shim(ty::ShimKind::AsyncDropGlueCtor(def_id, ty))
            } else {
                debug!(" => trivial async drop glue ctor");
                ty::InstanceKind::Shim(ty::ShimKind::AsyncDropGlueCtor(def_id, ty))
            }
        } else if tcx.is_async_drop_in_place_coroutine(def_id) {
            let ty = args.type_at(0);
            ty::InstanceKind::Shim(ty::ShimKind::AsyncDropGlue(def_id, ty))
        } else if tcx.def_kind(def_id) == DefKind::Fn
            && let Some(name) = tcx.codegen_fn_attrs(def_id).symbol_name
            && name.as_str().starts_with("llvm.")
        {
            debug!(" => LLVM intrinsic");
            ty::InstanceKind::LlvmIntrinsic(def_id)
        } else {
            debug!(" => free item");
            ty::InstanceKind::Item(def_id)
        };

        Ok(Some(Instance { def, args }))
    };
    debug!("resolve_instance: result={:?}", result);
    result
}

/// If `ty` is a "wrapper" around a single type that needs to be dropped, returns the wrapped type
/// (with all such wrappers removed). Otherwise returns `ty`.
///
/// A wrapper is a struct without a `Drop` impl, a tuple or a closure, where exactly one field
/// needs to be dropped, and all the other fields are trivially zero-sized (e.g. `PhantomData`).
/// The wrapped field is then located at offset zero of the wrapper, so a pointer to the wrapper is
/// also a valid pointer to the wrapped field, and the drop glue of the wrapper would do nothing
/// else than drop that field. We can thus use the drop glue of the wrapped type to drop the
/// wrapper, which avoids generating separate drop glue for each (instantiation of a) wrapper type.
///
/// This deliberately does not compute any layouts, as this function can be called while
/// optimizing MIR, where computing the layout of e.g. coroutines could cause query cycles.
fn peel_drop_glue_wrappers<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: ty::TypingEnv<'tcx>,
    mut ty: Ty<'tcx>,
) -> Ty<'tcx> {
    // The type of drop glue is a part of the type ID used for CFI, so do not share it.
    if tcx.sess.is_sanitizer_cfi_enabled() || tcx.sess.is_sanitizer_kcfi_enabled() {
        return ty;
    }

    'peel: loop {
        let fields: Vec<Ty<'tcx>> = match ty.kind() {
            ty::Adt(def, adt_args)
                if def.is_struct()
                    && !def.is_box()
                    && !def.repr().packed()
                    && def.destructor(tcx).is_none() =>
            {
                let mut fields = Vec::with_capacity(def.non_enum_variant().fields.len());
                for field in &def.non_enum_variant().fields {
                    let Ok(field_ty) =
                        tcx.try_normalize_erasing_regions(typing_env, field.ty(tcx, adt_args))
                    else {
                        return ty;
                    };
                    fields.push(field_ty);
                }
                fields
            }
            ty::Tuple(tys) => tys.to_vec(),
            ty::Closure(_, closure_args) => closure_args.as_closure().upvar_tys().to_vec(),
            _ => return ty,
        };

        let mut wrapped = None;
        for field_ty in fields {
            if field_ty.needs_drop(tcx, typing_env) {
                if wrapped.replace(field_ty).is_some() {
                    // More than one field needs to be dropped.
                    return ty;
                }
            } else if !is_trivially_zst(tcx, typing_env, field_ty, 0) {
                // The wrapped field might not be located at offset zero.
                return ty;
            }
        }

        match wrapped {
            // We need a thin pointer to the wrapped type, and the wrapped type has to be something
            // that has drop glue on its own.
            Some(wrapped)
                if wrapped.is_sized(tcx, typing_env)
                    && matches!(
                        wrapped.kind(),
                        ty::Closure(..)
                            | ty::CoroutineClosure(..)
                            | ty::Coroutine(..)
                            | ty::Tuple(..)
                            | ty::Adt(..)
                            | ty::Array(..)
                    ) =>
            {
                ty = wrapped;
                continue 'peel;
            }
            _ => return ty,
        }
    }
}

/// Returns `true` if `ty` is known to be a zero-sized type with an alignment of one, without
/// computing its layout. Returns `false` if that is not the case, or if we do not know.
fn is_trivially_zst<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: ty::TypingEnv<'tcx>,
    ty: Ty<'tcx>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    match ty.kind() {
        ty::FnDef(..) => true,
        ty::Tuple(tys) => tys.iter().all(|ty| is_trivially_zst(tcx, typing_env, ty, depth + 1)),
        ty::Closure(_, args) => args
            .as_closure()
            .upvar_tys()
            .iter()
            .all(|ty| is_trivially_zst(tcx, typing_env, ty, depth + 1)),
        ty::Adt(def, _) if def.is_phantom_data() => true,
        ty::Adt(def, args) if def.is_struct() && def.repr().align.is_none() => {
            def.non_enum_variant().fields.iter().all(|field| {
                tcx.try_normalize_erasing_regions(typing_env, field.ty(tcx, args))
                    .is_ok_and(|ty| is_trivially_zst(tcx, typing_env, ty, depth + 1))
            })
        }
        _ => false,
    }
}

fn resolve_associated_item<'tcx>(
    tcx: TyCtxt<'tcx>,
    trait_item_id: DefId,
    typing_env: ty::TypingEnv<'tcx>,
    trait_id: DefId,
    rcvr_args: GenericArgs<'tcx>,
) -> Result<Option<Instance<'tcx>>, ErrorGuaranteed> {
    debug!(?trait_item_id, ?typing_env, ?trait_id, ?rcvr_args, "resolve_associated_item");

    let trait_ref = ty::TraitRef::from_assoc(tcx, trait_id, rcvr_args);

    let input = typing_env.as_query_input(trait_ref);
    let vtbl = match tcx.codegen_select_candidate(input) {
        Ok(vtbl) => vtbl,
        Err(CodegenObligationError::Ambiguity | CodegenObligationError::Unimplemented) => {
            return Ok(None);
        }
        Err(CodegenObligationError::UnconstrainedParam(guar)) => return Err(guar),
    };

    // Now that we know which impl is being used, we can dispatch to
    // the actual function:
    Ok(match vtbl {
        traits::ImplSource::UserDefined(impl_data) => {
            debug!(
                "resolving ImplSource::UserDefined: {:?}, {:?}, {:?}, {:?}",
                typing_env, trait_item_id, rcvr_args, impl_data
            );
            assert!(!rcvr_args.has_infer());
            assert!(!trait_ref.has_infer());

            let trait_def_id = tcx.impl_trait_id(impl_data.impl_def_id);
            let trait_def = tcx.trait_def(trait_def_id);
            let leaf_def = trait_def
                .ancestors(tcx, impl_data.impl_def_id)?
                .leaf_def(tcx, trait_item_id)
                .unwrap_or_else(|| {
                    bug!("{:?} not found in {:?}", trait_item_id, impl_data.impl_def_id);
                });

            // Since this is a trait item, we need to see if the item is either a trait
            // default item or a specialization because we can't resolve those until we're
            // in `TypingMode::PostAnalysis`.
            //
            // NOTE: This should be kept in sync with the similar code in
            // `rustc_trait_selection::traits::project::assemble_candidates_from_impls()`.
            let eligible = if leaf_def.is_final() {
                // Non-specializable items are always projectable.
                true
            } else {
                as_normalized_as_typing_mode_permits(typing_env, trait_ref)
            };
            if !eligible {
                return Ok(None);
            }

            let PseudoCanonicalInput { typing_env, value: rcvr_args } =
                typing_env.with_post_analysis_normalized_invalidating_rigid_aliases(tcx, rcvr_args);
            let (infcx, param_env) = tcx.infer_ctxt().build_with_typing_env(typing_env);
            let args = rcvr_args.rebase_onto(tcx, trait_def_id, impl_data.args);
            let args = translate_args(
                &infcx,
                param_env,
                impl_data.impl_def_id,
                args,
                leaf_def.defining_node,
            );
            let args = infcx.tcx.erase_and_anonymize_regions(args);

            // HACK: We may have overlapping `dyn Trait` built-in impls and
            // user-provided blanket impls. Detect that case here, and return
            // ambiguity.
            //
            // This should not affect totally monomorphized contexts, only
            // resolve calls that happen polymorphically, such as the mir-inliner
            // and const-prop (and also some lints).
            let self_ty = rcvr_args.type_at(0);
            if !self_ty.is_known_rigid() {
                let clauses =
                    tcx.clauses_of(impl_data.impl_def_id).instantiate(tcx, impl_data.args).clauses;
                let sized_def_id = tcx.lang_items().sized_trait();
                // If we find a `Self: Sized` bound on the item, then we know
                // that `dyn Trait` can certainly never apply here.
                if !clauses.into_iter().filter_map(|p| p.as_trait_clause()).any(|clause| {
                    Some(clause.def_id()) == sized_def_id
                        && clause.skip_binder().self_ty() == self_ty
                }) {
                    return Ok(None);
                }
            }

            // Any final impl is required to define all associated items.
            if !leaf_def.item.defaultness(tcx).has_value() {
                let guar = tcx.dcx().span_delayed_bug(
                    tcx.def_span(leaf_def.item.def_id),
                    "missing value for assoc item in impl",
                );
                return Err(guar);
            }

            // Make sure that we're projecting to an item that has compatible args.
            // This may happen if we are resolving an instance before codegen, such
            // as during inlining. This check is also done in projection.
            if !tcx.check_args_compatible(leaf_def.item.def_id, args) {
                let guar = tcx.dcx().span_delayed_bug(
                    tcx.def_span(leaf_def.item.def_id),
                    "missing value for assoc item in impl",
                );
                return Err(guar);
            }

            // We check that the impl item is compatible with the trait item
            // because otherwise we may ICE in const eval due to type mismatches,
            // signature incompatibilities, etc.
            // NOTE: We could also only enforce this in `PostAnalysis`, which
            // is what CTFE and MIR inlining would care about anyways.
            if trait_item_id != leaf_def.item.def_id
                && let Some(leaf_def_item) = leaf_def.item.def_id.as_local()
            {
                tcx.ensure_result().compare_impl_item(leaf_def_item)?;
            }

            Some(ty::Instance::new_raw(leaf_def.item.def_id, args))
        }
        traits::ImplSource::Builtin(BuiltinImplSource::Object(_), _) => {
            let trait_ref = ty::TraitRef::from_assoc(tcx, trait_id, rcvr_args);

            // `final` methods should be called directly.
            if tcx.defaultness(trait_item_id).is_final() {
                return Ok(Some(ty::Instance::new_raw(trait_item_id, rcvr_args)));
            }

            if !as_normalized_as_typing_mode_permits(typing_env, trait_ref) {
                // We only resolve totally substituted vtable entries.
                None
            } else {
                tcx.first_method_vtable_slot(trait_ref).and_then(|vtable_base| {
                    let offset = tcx
                        .own_existential_vtable_entries(trait_id)
                        .iter()
                        .copied()
                        .position(|def_id| def_id == trait_item_id);

                    offset.map(|offset| Instance {
                        def: ty::InstanceKind::Virtual(trait_item_id, vtable_base + offset),
                        args: rcvr_args,
                    })
                })
            }
        }
        traits::ImplSource::Builtin(BuiltinImplSource::Misc | BuiltinImplSource::Trivial, _) => {
            if tcx.is_lang_item(trait_ref.def_id, LangItem::Clone) {
                let self_ty = trait_ref.self_ty();
                match self_ty.kind() {
                    ty::FnDef(..)
                    | ty::FnPtr(..)
                    | ty::Coroutine(..)
                    | ty::CoroutineWitness(..)
                    | ty::Closure(..)
                    | ty::CoroutineClosure(..)
                    | ty::Tuple(..) => {}
                    _ => return Ok(None),
                };

                match tcx.as_lang_item(trait_item_id) {
                    Some(LangItem::CloneFn) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::Clone(trait_item_id, self_ty)),
                        args: rcvr_args,
                    }),
                    Some(LangItem::CloneFromFn) => {
                        // Use the default `fn clone_from` from `trait Clone`.
                        let args = tcx.erase_and_anonymize_regions(rcvr_args);
                        Some(ty::Instance::new_raw(trait_item_id, args))
                    }
                    _ => bug!("unknown `Clone` item"),
                }
            } else if tcx.is_lang_item(trait_ref.def_id, LangItem::FnPtrTrait) {
                let self_ty = trait_ref.self_ty();
                if !matches!(self_ty.kind(), ty::FnPtr(..)) {
                    return Ok(None);
                }
                match tcx.as_lang_item(trait_item_id) {
                    Some(LangItem::FnPtrFromPtr) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::FnPtrFromPtr(
                            trait_item_id,
                            self_ty,
                        )),
                        args: rcvr_args,
                    }),
                    _ => bug!("Unknown item for FnPtr: {:?}", trait_item_id),
                }
            } else if tcx.is_lang_item(trait_ref.def_id, LangItem::FnAddrTrait) {
                let self_ty = trait_ref.self_ty();
                if !matches!(self_ty.kind(), ty::FnPtr(..) | ty::FnDef(..) | ty::Closure(..)) {
                    return Ok(None);
                }
                match tcx.as_lang_item(trait_item_id) {
                    Some(LangItem::FnAddrAsPtr) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::FnAddrAsPtr(
                            trait_item_id,
                            self_ty,
                        )),
                        args: rcvr_args,
                    }),
                    Some(LangItem::FnAddrAddrFn) => Some(Instance {
                        def: ty::InstanceKind::Item(trait_item_id),
                        args: rcvr_args,
                    }),
                    _ => bug!("Unknown item for FnAddr: {:?}", trait_item_id),
                }
            } else if tcx.is_lang_item(trait_ref.def_id, LangItem::FnStaticTrait) {
                let self_ty = trait_ref.self_ty();
                if !matches!(self_ty.kind(), ty::FnDef(..) | ty::Closure(..)) {
                    return Ok(None);
                }
                match tcx.as_lang_item(trait_item_id) {
                    Some(LangItem::FnStaticInstance) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::FnStaticInstance(
                            trait_item_id,
                            self_ty,
                        )),
                        args: rcvr_args,
                    }),
                    Some(LangItem::FnStaticAsPtr) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::FnStaticAsPtr(
                            trait_item_id,
                            self_ty,
                        )),
                        args: rcvr_args,
                    }),
                    _ => bug!("Unknown item for FnStatic: {:?}", trait_item_id),
                }
            } else if let Some(target_kind) = tcx.fn_trait_kind_from_def_id(trait_ref.def_id) {
                // FIXME: This doesn't check for malformed libcore that defines, e.g.,
                // `trait Fn { fn call_once(&self) { .. } }`. This is mostly for extension
                // methods.
                if cfg!(debug_assertions)
                    && ![sym::call, sym::call_mut, sym::call_once]
                        .contains(&tcx.item_name(trait_item_id))
                {
                    // For compiler developers who'd like to add new items to `Fn`/`FnMut`/`FnOnce`,
                    // you either need to generate a shim body, or perhaps return
                    // `InstanceKind::Item` pointing to a trait default method body if
                    // it is given a default implementation by the trait.
                    bug!(
                        "no definition for `{trait_ref}::{}` for built-in callable type",
                        tcx.item_name(trait_item_id)
                    )
                }
                match rcvr_args.type_at(0).kind() {
                    ty::Closure(closure_def_id, args) => {
                        Some(Instance::resolve_closure(tcx, closure_def_id, args, target_kind))
                    }
                    ty::FnDef(..) | ty::FnPtr(..) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::FnPtr(
                            trait_item_id,
                            rcvr_args.type_at(0),
                        )),
                        args: rcvr_args,
                    }),
                    ty::CoroutineClosure(coroutine_closure_def_id, args) => {
                        // When a coroutine-closure implements the `Fn` traits, then it
                        // always dispatches to the `FnOnce` implementation. This is to
                        // ensure that the `closure_kind` of the resulting closure is in
                        // sync with the built-in trait implementations (since all of the
                        // implementations return `FnOnce::Output`).
                        if ty::ClosureKind::FnOnce == args.as_coroutine_closure().kind() {
                            Some(Instance::new_raw(coroutine_closure_def_id, args))
                        } else {
                            Some(Instance {
                                def: ty::InstanceKind::Shim(
                                    ty::ShimKind::ConstructCoroutineInClosure {
                                        coroutine_closure_def_id,
                                        receiver_by_ref: target_kind != ty::ClosureKind::FnOnce,
                                    },
                                ),
                                args,
                            })
                        }
                    }
                    _ => bug!(
                        "no built-in definition for `{trait_ref}::{}` for non-fn type",
                        tcx.item_name(trait_item_id)
                    ),
                }
            } else if let Some(target_kind) = tcx.async_fn_trait_kind_from_def_id(trait_ref.def_id)
            {
                match rcvr_args.type_at(0).kind() {
                    ty::CoroutineClosure(coroutine_closure_def_id, args) => {
                        if target_kind == ClosureKind::FnOnce
                            && args.as_coroutine_closure().kind() != ClosureKind::FnOnce
                        {
                            // If we're computing `AsyncFnOnce` for a by-ref closure then
                            // construct a new body that has the right return types.
                            Some(Instance {
                                def: ty::InstanceKind::Shim(
                                    ty::ShimKind::ConstructCoroutineInClosure {
                                        coroutine_closure_def_id,
                                        receiver_by_ref: false,
                                    },
                                ),
                                args,
                            })
                        } else {
                            Some(Instance::new_raw(coroutine_closure_def_id, args))
                        }
                    }
                    ty::Closure(closure_def_id, args) => {
                        Some(Instance::resolve_closure(tcx, closure_def_id, args, target_kind))
                    }
                    ty::FnDef(..) | ty::FnPtr(..) => Some(Instance {
                        def: ty::InstanceKind::Shim(ty::ShimKind::FnPtr(
                            trait_item_id,
                            rcvr_args.type_at(0),
                        )),
                        args: rcvr_args,
                    }),
                    _ => bug!(
                        "no built-in definition for `{trait_ref}::{}` for non-lending-closure type",
                        tcx.item_name(trait_item_id)
                    ),
                }
            } else if tcx.is_lang_item(trait_ref.def_id, LangItem::TransmuteTrait) {
                let name = tcx.item_name(trait_item_id);
                assert_eq!(name, sym::transmute);
                let args = tcx.erase_and_anonymize_regions(rcvr_args);
                Some(ty::Instance::new_raw(trait_item_id, args))
            } else if tcx.is_lang_item(trait_ref.def_id, LangItem::Field) {
                if tcx.is_lang_item(trait_item_id, LangItem::FieldOffset) {
                    let self_ty = trait_ref.self_ty();
                    match self_ty.kind() {
                        ty::Adt(def, _) if def.is_field_representing_type() => {}
                        _ => bug!("expected field representing type, found {self_ty}"),
                    }
                    Some(Instance {
                        def: ty::InstanceKind::Item(
                            tcx.lang_items().get(LangItem::FieldOffset).unwrap(),
                        ),
                        args: rcvr_args,
                    })
                } else {
                    bug!("unexpected associated associated item")
                }
            } else {
                Instance::try_resolve_item_for_coroutine(tcx, trait_item_id, trait_id, rcvr_args)
            }
        }
        traits::ImplSource::Param(..)
        | traits::ImplSource::Builtin(BuiltinImplSource::TraitUpcasting { .. }, _) => None,
    })
}

/// Only reveal a specializable default if we're past type-checking
/// and the obligation is monomorphic, otherwise passes such as
/// transmute checking and polymorphic MIR optimizations could
/// get a result which isn't correct for all monomorphizations.
fn as_normalized_as_typing_mode_permits(
    typing_env: ty::TypingEnv<'_>,
    trait_ref: ty::TraitRef<'_>,
) -> bool {
    match typing_env.typing_mode().assert_not_erased() {
        ty::TypingMode::Coherence
        | ty::TypingMode::Typeck { .. }
        | ty::TypingMode::PostTypeckThroughBorrowck { .. }
        | ty::TypingMode::Reflection
        | ty::TypingMode::PostBorrowck { .. } => false,
        ty::TypingMode::PostAnalysis | ty::TypingMode::Codegen => {
            !trait_ref.still_further_specializable()
        }
    }
}

pub(crate) fn provide(providers: &mut Providers) {
    *providers = Providers { resolve_instance_raw, ..*providers };
}
