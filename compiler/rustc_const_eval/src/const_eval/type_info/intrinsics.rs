use rustc_abi::{FIRST_VARIANT, FieldIdx, VariantIdx};
use rustc_ast::Mutability;
use rustc_attr_ir::{HasAttrs, LangItem};
use rustc_hir::def_id::CRATE_DEF_ID;
use rustc_infer::infer::TyCtxtInferExt;
use rustc_infer::traits::ObligationCause;
use rustc_middle::mir;
use rustc_middle::ty::layout::{HasTyCtxt, HasTypingEnv};
use rustc_middle::ty::{self, AssocTag, FieldInfo, Instance, ScalarInt, Ty, TypeVisitableExt};
use rustc_span::{Symbol, span_bug, sym};
use rustc_trait_selection::traits::ObligationCtxt;

use crate::const_eval::CompileTimeMachine;
use crate::interpret::Immediate::ScalarPair;
use crate::interpret::{
    CtfeProvenance, FnVal, Immediate, InterpCx, InterpResult, OpTy, PlaceTy, Scalar,
    ensure_monomorphic_enough, interp_ok, throw_ub, type_implements_dyn_trait,
};

impl<'tcx> InterpCx<'tcx, CompileTimeMachine<'tcx>> {
    /// intrinsics related to type_info
    pub(crate) fn call_type_info_intrinsic(
        &mut self,
        intrinsic_name: Symbol,
        instance: ty::Instance<'tcx>,
        args: &[OpTy<'tcx>],
        dest: &PlaceTy<'tcx, CtfeProvenance>,
        target: Option<mir::BasicBlock>,
    ) -> InterpResult<'tcx, bool> {
        match intrinsic_name {
            sym::type_id_vtable => {
                let tp_ty = self.read_type_id(&args[0])?;
                let result_ty = self.read_type_id(&args[1])?;

                let (implements_trait, preds) = type_implements_dyn_trait(self, tp_ty, result_ty)?;

                if implements_trait {
                    let vtable_ptr = self.get_vtable_ptr(tp_ty, preds)?;
                    // Writing a non-null pointer into an `Option<NonNull>` will automatically make it `Some`.
                    self.write_pointer(vtable_ptr, dest)?;
                } else {
                    // Write `None`
                    self.write_discriminant(FIRST_VARIANT, dest)?;
                }
            }

            sym::type_id_type_of => {
                let ty = self.read_type_id(&args[0])?;
                self.write_type_kind(ty, dest)?;
            }

            sym::type_id_is_signed => {
                let ty = self.read_type_id(&args[0])?;
                self.write_scalar(Scalar::from_bool(ty.signedness().is_signed()), dest)?;
            }

            sym::type_id_points_mutably => {
                let ty: Ty<'tcx> = self.read_type_id(&args[0])?;
                let is_mutable = matches!(
                    ty.kind(),
                    ty::RawPtr(_, Mutability::Mut) | ty::Ref(_, _, Mutability::Mut)
                );
                self.write_scalar(Scalar::from_bool(is_mutable), dest)?;
            }

            sym::type_id_size_of => {
                let ty = self.read_type_id(&args[0])?;
                let layout = self.layout_of(ty)?;

                self.write_option(layout.is_sized().then(|| ()), dest, |ecx, field, _| {
                    ecx.write_scalar(
                        ScalarInt::try_from_target_usize(layout.size.bytes(), ecx.tcx.tcx).unwrap(),
                        &field,
                    )
                })?
            }

            sym::type_id_align_of => {
                let ty = self.read_type_id(&args[0])?;
                let layout = self.layout_of(ty)?;

                self.write_scalar(
                    ScalarInt::try_from_target_usize(layout.align.bytes(), self.tcx.tcx).unwrap(),
                    dest,
                )?;
            }

            sym::type_id_element_ty => {
                let ty = self.read_type_id(&args[0])?;

                self.write_option(
                    match ty.kind() {
                        ty::Array(ty, _) | ty::Slice(ty) => Some(ty),
                        _ => None,
                    },
                    dest,
                    |ecx, place, ty| ecx.write_type_id(ty, &place),
                )?
            }

            sym::type_id_array_len => {
                let ty = self.read_type_id(&args[0])?;
                let len = if let ty::Array(_, len) = ty.kind() {
                    len.to_leaf().to_target_usize(self.tcx.tcx())
                } else {
                    0
                };
                self.write_scalar(Scalar::from_target_usize(len, self), dest)?;
            }

            sym::type_id_fields => {
                let ty = self.read_type_id(&args[0])?;
                let exposed_variant_idx = self.read_target_usize(&args[1])? as usize;

                let variants_num = ty
                    .ty_adt_def()
                    .map(|adt_def| self.get_reflected_variants_count(adt_def))
                    .unwrap_or(1);
                if exposed_variant_idx >= variants_num {
                    throw_ub!(BoundsCheckFailed {
                        len: variants_num as u64,
                        index: exposed_variant_idx as u64
                    });
                }

                let fields_num = match ty.kind() {
                    ty::Adt(adt_def, _) => {
                        let (_idx, variant) =
                            self.get_reflected_variants(adt_def)[exposed_variant_idx];
                        let fields = self.get_reflected_fields(variant);
                        fields.len()
                    }
                    ty::Tuple(fields) => fields.len(),
                    _ => 0, // Other types have no fields
                };

                self.write_scalar(Scalar::from_target_usize(fields_num as u64, self), dest)?;
            }

            sym::type_id_field_representing => {
                let ty = self.read_type_id(&args[0])?;
                // These indices index into the exposed variants/fields. For SemVer reasons,
                // they might not match the actual indices of the variants/fields on the ADT.
                // We thus need to "translate" them to get the correct variant/field.
                let exposed_variant_idx = self.read_target_usize(&args[1])? as usize;
                let exposed_field_idx = self.read_target_usize(&args[2])? as usize;

                let variants_num = ty
                    .ty_adt_def()
                    .map(|adt_def| self.get_reflected_variants_count(adt_def))
                    .unwrap_or(1);
                if exposed_variant_idx >= variants_num {
                    throw_ub!(BoundsCheckFailed {
                        len: variants_num as u64,
                        index: exposed_variant_idx as u64
                    });
                }

                let (fields_num, variant_idx, field_idx) = match ty.kind() {
                    ty::Adt(adt_def, _) => {
                        let (variant_idx, variant) =
                            self.get_reflected_variants(adt_def)[exposed_variant_idx];
                        let fields = self.get_reflected_fields(variant);

                        let Some((field_idx, _field)) = fields.get(exposed_field_idx) else {
                            throw_ub!(BoundsCheckFailed {
                                len: fields.len() as u64,
                                index: exposed_field_idx as u64
                            });
                        };
                        (fields.len(), variant_idx, *field_idx)
                    }
                    ty::Tuple(fields) => (
                        fields.len(),
                        VariantIdx::from_usize(exposed_variant_idx),
                        FieldIdx::from(exposed_field_idx),
                    ),
                    _ => (
                        /* fields_num */ 0,
                        VariantIdx::from_usize(exposed_variant_idx),
                        FieldIdx::from_usize(exposed_field_idx),
                    ), // Other types have no fields
                };
                if exposed_field_idx >= fields_num {
                    throw_ub!(BoundsCheckFailed {
                        len: fields_num as u64,
                        index: exposed_field_idx as u64
                    });
                }

                let frt = Ty::new_field_representing_type(*self.tcx, ty, variant_idx, field_idx);
                self.write_type_id(frt, dest)?;
            }

            sym::type_id_function_ptr => {
                let ty = self.read_type_id(&args[0])?;

                self.write_option(
                    match ty.kind() {
                        ty::FnPtr(sig, fn_header) => Some((sig, fn_header)),
                        _ => None,
                    },
                    dest,
                    |ecx, place, (sig, fn_header)| {
                        // FIXME: handle lifetime bounds
                        let sig = ecx.tcx.instantiate_bound_regions_with_erased(sig);
                        ecx.write_fn_ptr_type_info(place, &sig, &fn_header)
                    },
                )?
            }

            sym::type_id_dyn_trait => {
                let ty: Ty<'tcx> = self.read_type_id(&args[0])?;
                self.write_option(
                    match ty.kind() {
                        ty::Dynamic(p, r) => Some((p, r)),
                        _ => None,
                    },
                    dest,
                    |ecx, place, (p, r)| ecx.write_dyn_trait_type_info(place, p, r),
                )?
            }

            sym::type_id_points_to => {
                let ty = self.read_type_id(&args[0])?;
                self.write_option(
                    match ty.kind() {
                        ty::RawPtr(pointee_ty, _) | ty::Ref(_, pointee_ty, _) => Some(pointee_ty),
                        _ => None,
                    },
                    dest,
                    |ecx, place, pointee_ty| ecx.write_type_id(pointee_ty, &place),
                )?
            }

            sym::type_id_variants => {
                let ty = self.read_type_id(&args[0])?;
                let variants_num =
                    ty.ty_adt_def().map(|def| self.get_reflected_variants_count(def)).unwrap_or(1);
                self.write_scalar(Scalar::from_target_usize(variants_num as u64, self), dest)?;
            }

            sym::type_id_variant_getter => {
                let ty = self.read_type_id(&args[0])?;
                let getter_def_id =
                    self.tcx().require_lang_item(LangItem::VariantGetter, rustc_span::DUMMY_SP);
                let generic_arg = self.tcx().mk_args(&[ty.into()]);
                let instance = Instance::expect_resolve(
                    self.tcx(),
                    self.typing_env(),
                    getter_def_id,
                    generic_arg,
                    rustc_span::DUMMY_SP,
                );
                let fn_ptr = self.fn_ptr(FnVal::Instance(instance));
                self.write_pointer(fn_ptr, dest)?;
            }

            sym::type_id_variant_lookup_table => {
                let ty = instance.args.first().expect("has one generic").expect_ty();
                self.write_slice_of_discriminant(dest, ty)?;
            }

            sym::type_id_variant_name => {
                let base = self.read_type_id(&args[0])?;

                let field_name = if let ty::Adt(def, _) = base.kind() {
                    // For SemVer reasons, this index might not match the actual index of the
                    // variant on the ADT. We thus need to "translate" it to get the correct variant.
                    let exposed_variant_idx = self.read_target_usize(&args[1])? as usize;
                    let variants = self.get_reflected_variants(def);
                    if exposed_variant_idx >= variants.len() {
                        throw_ub!(BoundsCheckFailed {
                            len: def.variants().len() as u64,
                            index: exposed_variant_idx as u64
                        });
                    }

                    let (_idx, variant) = variants[exposed_variant_idx];
                    variant.name
                } else {
                    span_bug!(self.cur_span(), "expected enum type, got {base}")
                };
                let ptr = self.allocate_bytes_dedup(field_name.as_str().as_bytes())?;
                self.write_immediate(
                    Immediate::ScalarPair(
                        Scalar::from_pointer(ptr, self),
                        Scalar::from_target_usize(field_name.as_str().len() as u64, self),
                    ),
                    dest,
                )?;
            }

            sym::type_id_variant_reflected_attrs => {
                let base = self.read_type_id(&args[0])?;

                if let ty::Adt(def, _) = base.kind() {
                    // For SemVer reasons, this index might not match the actual index of the
                    // variant on the ADT. We thus need to "translate" it to get the correct variant.
                    let exposed_variant_idx = self.read_target_usize(&args[1])? as usize;
                    let variants = self.get_reflected_variants(def);
                    if exposed_variant_idx >= variants.len() {
                        throw_ub!(BoundsCheckFailed {
                            len: def.variants().len() as u64,
                            index: exposed_variant_idx as u64
                        });
                    }

                    let (_idx, variant) = variants[exposed_variant_idx];
                    self.write_reflect_attributes(dest, variant.def_id.get_attrs(&self.tcx))?;
                } else {
                    span_bug!(self.cur_span(), "expected enum type, got {base}")
                };
            }

            sym::type_id_variant_non_exhaustive => {
                let base = self.read_type_id(&args[0])?;

                let non_exhaustive = if let ty::Adt(def, _) = base.kind() {
                    // For SemVer reasons, this index might not match the actual index of the
                    // variant on the ADT. We thus need to "translate" it to get the correct variant.
                    let exposed_variant_idx = self.read_target_usize(&args[1])? as usize;
                    let variants = self.get_reflected_variants(def);
                    if exposed_variant_idx >= variants.len() {
                        throw_ub!(BoundsCheckFailed {
                            len: def.variants().len() as u64,
                            index: exposed_variant_idx as u64
                        });
                    }

                    let (_idx, variant) = variants[exposed_variant_idx];
                    variant.is_field_list_non_exhaustive()
                } else {
                    span_bug!(self.cur_span(), "expected enum type, got {base}")
                };
                self.write_scalar(Scalar::from_bool(non_exhaustive), dest)?;
            }

            sym::type_id_field_representing_field_offset => {
                let frt_ty = self.read_type_id(&args[0])?;

                let (ty, variant, field) = if let ty::Adt(def, args) = frt_ty.kind()
                    && let Some(FieldInfo { base, variant_idx, field_idx, .. }) =
                        def.field_representing_type_info(self.tcx.tcx, args)
                {
                    (base, variant_idx, field_idx)
                } else {
                    span_bug!(self.cur_span(), "expected field representing type, got {frt_ty}")
                };
                let layout = self.layout_of(ty)?;
                let cx = ty::layout::LayoutCx::new(self.tcx.tcx, self.typing_env());

                let layout = layout.for_variant(&cx, variant);
                let offset = layout.fields.offset(field.index()).bytes();

                self.write_scalar(Scalar::from_target_usize(offset, self), dest)?;
            }

            sym::type_id_field_representing_outer_type_id => {
                let frt_ty = self.read_type_id(&args[0])?;

                let field_ty = if let ty::Adt(def, args) = frt_ty.kind()
                    && let Some(FieldInfo { ty, .. }) =
                        def.field_representing_type_info(self.tcx.tcx, args)
                {
                    self.tcx
                        .normalize_erasing_regions(self.typing_env(), ty::Unnormalized::new_wip(ty))
                } else {
                    span_bug!(self.cur_span(), "expected field representing type, got {frt_ty}")
                };
                self.write_type_id(field_ty, dest)?;
            }

            sym::type_id_reflected_attrs => {
                let ty = self.read_type_id(&args[0])?;
                let attrs = match ty.kind() {
                    ty::Adt(def, args)
                        if let Some(FieldInfo { base, variant_idx, field_idx, .. }) =
                            def.field_representing_type_info(self.tcx(), args) =>
                    {
                        match base.kind() {
                            ty::Adt(base_def, _) => {
                                let field = &base_def.variants()[variant_idx].fields[field_idx];
                                field.did.get_attrs(&self.tcx)
                            }
                            ty::Tuple(_) => &[],
                            _ => {
                                // only adts and tuples have fields
                                span_bug!(self.cur_span(), "expected adt or tuple type, got {ty}");
                            }
                        }
                    }
                    ty::Adt(def, _) => def.did().get_attrs(&self.tcx),
                    _ => &[],
                };

                self.write_reflect_attributes(dest, attrs)?;
            }

            sym::type_id_docs => {
                let ty = self.read_type_id(&args[0])?;
                let attrs = match ty.kind() {
                    ty::Adt(def, args)
                        if let Some(FieldInfo { base, variant_idx, field_idx, .. }) =
                            def.field_representing_type_info(self.tcx(), args) =>
                    {
                        match base.kind() {
                            ty::Adt(base_def, _) => {
                                let field = &base_def.variants()[variant_idx].fields[field_idx];
                                Some(field.did)
                            }
                            ty::Tuple(_) => None,
                            _ => {
                                // only adts and tuples have fields
                                span_bug!(self.cur_span(), "expected adt or tuple type, got {ty}");
                            }
                        }
                    }
                    ty::Adt(def, _) => Some(def.did()),
                    _ => None,
                };

                self.write_doc_attributes(dest, attrs)?;
            }

            sym::type_id_variant_docs => {
                let base = self.read_type_id(&args[0])?;

                if let ty::Adt(def, _) = base.kind() {
                    // For SemVer reasons, this index might not match the actual index of the
                    // variant on the ADT. We thus need to "translate" it to get the correct variant.
                    let exposed_variant_idx = self.read_target_usize(&args[1])? as usize;
                    let variants = self.get_reflected_variants(def);
                    if exposed_variant_idx >= variants.len() {
                        throw_ub!(BoundsCheckFailed {
                            len: def.variants().len() as u64,
                            index: exposed_variant_idx as u64
                        });
                    }

                    let (_idx, variant) = variants[exposed_variant_idx];
                    self.write_doc_attributes(dest, Some(variant.def_id))?;
                } else {
                    span_bug!(self.cur_span(), "expected enum type, got {base}")
                };
            }

            sym::type_id_generics => {
                let ty = self.read_type_id(&args[0])?;
                self.write_type_id_generics(dest, ty)?;
            }

            sym::type_id_name => {
                let ty = self.read_type_id(&args[0])?;
                ensure_monomorphic_enough(ty)?;
                let name = crate::util::type_name(self.tcx(), ty);
                let ptr = self.allocate_bytes_dedup(name.as_str().as_bytes())?;
                self.write_immediate(
                    ScalarPair(
                        Scalar::from_pointer(ptr, self),
                        Scalar::from_target_usize(name.as_str().len() as u64, self),
                    ),
                    dest,
                )?;
            }

            sym::type_id_non_exhaustive => {
                let ty = self.read_type_id(&args[0])?;

                // FIXME(reflection): need a way to obtain non-exhaustiveness of a variant's fields.
                let non_exhaustive = if let ty::Adt(def, _) = ty.kind() {
                    if def.is_enum() {
                        def.is_variant_list_non_exhaustive()
                    } else {
                        def.non_enum_variant().is_field_list_non_exhaustive()
                    }
                } else {
                    false
                };

                self.write_scalar(Scalar::from_bool(non_exhaustive), dest)?;
            }

            sym::type_id_fn_def_to_fn_ptr => {
                let tcx = self.tcx();

                let ty = self.read_type_id(&args[0])?;
                let ty_exp = instance.args.type_at(0); // Note: early bound lifetime parameters are erased

                let (infcx, param_env) =
                    self.tcx.infer_ctxt().build_with_typing_env(self.typing_env());
                let ocx = ObligationCtxt::new(&infcx);
                let cause = ObligationCause::dummy();

                let res = if !ty_exp.has_erased_regions() // erased regions are incomparable
                    && !ty.has_erased_regions()
                    && ty_exp.is_fn_ptr()
                    && ty.is_fn()
                    && self.fn_def_to_fn_ptr_coercible(ty)
                    && ocx.sup(&cause, param_env, ty_exp.fn_sig(tcx), ty.fn_sig(tcx)).is_ok()
                    && ocx.evaluate_obligations_error_on_ambiguity().no_errors()
                    && ocx.resolve_regions(CRATE_DEF_ID, param_env, []).is_empty()
                    && let ty::FnDef(def_id, args) = ty.kind()
                    && let Some(inst) = ty::Instance::resolve_for_fn_ptr(
                        tcx,
                        self.typing_env(),
                        def_id,
                        args.no_bound_vars().unwrap(),
                    ) {
                    Some(self.fn_ptr(FnVal::Instance(inst)))
                } else {
                    None
                };

                self.write_option(res, dest, |s, dest, ptr| s.write_pointer(ptr, &dest))?;
            }

            sym::type_id_fn_def_to_code => {
                let ty = self.read_type_id(&args[0])?;

                let res = if let ty::FnDef(def_id, args) = ty.kind()
                    && self.fn_def_to_fn_ptr_coercible(ty)
                    && let Some(inst) = ty::Instance::resolve_for_fn_ptr(
                        self.tcx(),
                        self.typing_env(),
                        def_id,
                        args.no_bound_vars().unwrap(),
                    ) {
                    Some(self.fn_ptr(FnVal::Instance(inst)))
                } else {
                    None
                };

                self.write_option(res, dest, |s, dest, ptr| s.write_pointer(ptr, &dest))?;
            }

            sym::type_id_get_impl_fn_ty => {
                let tcx = self.tcx();

                let ty = self.read_type_id(&args[0])?;
                let name = Symbol::intern(self.read_str(&self.deref_pointer(&args[1])?)?);

                self.write_option(
                    self.get_vis_impl_item(ty, AssocTag::Fn, name)
                        .filter(|(itm, args)| tcx.generics_of(itm.def_id).count() == args.len())
                        .map(|(itm, args)| {
                            self.tcx.normalize_erasing_regions(
                                self.typing_env(),
                                tcx.type_of(itm.def_id).instantiate(tcx, args),
                            )
                        }),
                    dest,
                    |s, dest, ty| s.write_type_id(ty, &dest),
                )?;
            }

            sym::type_id_get_impl_const => {
                let tcx = self.tcx();

                let ty = self.read_type_id(&args[0])?;
                let name = Symbol::intern(self.read_str(&self.deref_pointer(&args[1])?)?);

                let res = if let Some((itm, args)) =
                    self.get_vis_impl_item(ty, AssocTag::Const, name)
                    && tcx.generics_of(itm.def_id).count() == args.len()
                {
                    let itm_ty = self.tcx.normalize_erasing_regions(
                        self.typing_env(),
                        tcx.type_of(itm.def_id).instantiate(tcx, args),
                    );

                    if let Ok(Some(instance)) =
                        ty::Instance::try_resolve(tcx, self.typing_env(), itm.def_id, args)
                    {
                        Some((itm_ty, self.eval_global(instance)?.ptr()))
                    } else {
                        None
                    }
                } else {
                    None
                };

                self.write_option(res, dest, |s, dest, (ty, ptr)| {
                    let ty_place = s.project_field(&dest, FieldIdx::ZERO)?;
                    s.write_type_id(ty, &ty_place)?;

                    let ptr_place = s.project_field(&dest, FieldIdx::ONE)?;
                    s.write_pointer(ptr, &ptr_place)
                })?;
            }
            _ => return interp_ok(false),
        }

        self.return_to_block(target)?;
        interp_ok(true)
    }
}
