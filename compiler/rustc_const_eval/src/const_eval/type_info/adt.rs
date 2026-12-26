use rustc_abi::{FieldIdx, VariantIdx};
use rustc_attr_ir::InlineAttr;
use rustc_infer::infer::TyCtxtInferExt;
use rustc_infer::traits::{Obligation, ObligationCause};
use rustc_middle::ty::layout::{HasTyCtxt, HasTypingEnv};
use rustc_middle::ty::{
    self, AdtDef, AssocItem, AssocTag, Const, ConstKind, FieldDef, GenericArgKind, GenericArgs,
    Region, ScalarInt, Ty, TypeVisitableExt, VariantDef,
};
use rustc_span::{DUMMY_SP, Ident, Symbol, bug, span_bug, sym};
use rustc_trait_selection::traits::ObligationCtxt;

use crate::const_eval::CompileTimeMachine;
use crate::interpret::{
    CtfeProvenance, InterpCx, InterpResult, MPlaceTy, Projectable, Writeable, interp_ok,
};

impl<'tcx> InterpCx<'tcx, CompileTimeMachine<'tcx>> {
    pub(crate) fn write_slice_of_discriminant(
        &mut self,
        place: &impl Writeable<'tcx, CtfeProvenance>,
        ty: Ty<'tcx>,
    ) -> InterpResult<'tcx, ()> {
        let cast_to = ty.discriminant_ty(*self.tcx);
        let discriminant_size = cast_to.primitive_size(*self.tcx);

        let num_variants = if let ty::Adt(def, _) = ty.kind()
            && def.is_enum()
        {
            def.variants().len() as u64
        } else {
            0
        };
        self.allocate_fill_and_write_slice_ptr(place, num_variants, |this, i, place| {
            let discriminant = ty
                .discriminant_for_variant(*this.tcx, VariantIdx::from_usize(i as usize))
                .expect("i is in range")
                .val;
            let discriminant = ScalarInt::try_from_uint(discriminant, discriminant_size)
                .expect("discriminant ty fits the current value");
            this.write_scalar(discriminant, &place)
        })
    }

    pub(super) fn write_generics(
        &mut self,
        place: &impl Writeable<'tcx, CtfeProvenance>,
        generics: GenericArgs<'tcx>,
    ) -> InterpResult<'tcx> {
        self.allocate_fill_and_write_slice_ptr(place, generics.len() as u64, |this, i, place| {
            match generics[i as usize].kind() {
                GenericArgKind::Lifetime(region) => this.write_generic_lifetime(region, place),
                GenericArgKind::Type(ty) => this.write_generic_type(ty, place),
                GenericArgKind::Const(c) => this.write_generic_const(c, place),
            }
        })
    }

    fn write_generic_lifetime(
        &mut self,
        _region: Region<'tcx>,
        place: MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let (variant_idx, _) = self.project_downcast_named(&place, sym::Lifetime)?;
        self.write_discriminant(variant_idx, &place)?;
        interp_ok(())
    }

    fn write_generic_type(&mut self, ty: Ty<'tcx>, place: MPlaceTy<'tcx>) -> InterpResult<'tcx> {
        let (variant_idx, variant_place) = self.project_downcast_named(&place, sym::Type)?;
        let generic_type_place = self.project_field(&variant_place, FieldIdx::ZERO)?;

        for (field_idx, field_def) in generic_type_place
            .layout()
            .ty
            .ty_adt_def()
            .unwrap()
            .non_enum_variant()
            .fields
            .iter_enumerated()
        {
            let field_place = self.project_field(&generic_type_place, field_idx)?;
            match field_def.name {
                sym::ty => self.write_type_id(ty, &field_place)?,
                other => span_bug!(self.tcx.def_span(field_def.did), "unimplemented field {other}"),
            }
        }

        self.write_discriminant(variant_idx, &place)?;
        interp_ok(())
    }

    fn write_generic_const(&mut self, c: Const<'tcx>, place: MPlaceTy<'tcx>) -> InterpResult<'tcx> {
        let ConstKind::Value(c) = c.kind() else { bug!("expected a computed const, got {c:?}") };

        let (variant_idx, variant_place) = self.project_downcast_named(&place, sym::Const)?;
        let const_place = self.project_field(&variant_place, FieldIdx::ZERO)?;

        for (field_idx, field_def) in const_place
            .layout()
            .ty
            .ty_adt_def()
            .unwrap()
            .non_enum_variant()
            .fields
            .iter_enumerated()
        {
            let field_place = self.project_field(&const_place, field_idx)?;
            match field_def.name {
                sym::ty => self.write_type_id(c.ty, &field_place)?,
                other => span_bug!(self.tcx.def_span(field_def.did), "unimplemented field {other}"),
            }
        }

        self.write_discriminant(variant_idx, &place)?;
        interp_ok(())
    }

    // Copy of FnCtxt::sig_for_fn_def_coercion without safety checks
    pub(crate) fn fn_def_to_fn_ptr_coercible(&self, fndef: Ty<'tcx>) -> bool {
        let tcx = self.tcx();

        let ty::FnDef(def_id, _) = fndef.kind() else {
            unreachable!("`fn_def_to_fn_ptr_coercible` called with non-fndef {:?}", fndef);
        };

        // Intrinsics are not coercible to function pointers
        if tcx.intrinsic(def_id).is_some() {
            return false;
        }

        // functions with #[rustc_force_inline] are not codegened and cannot have an FnPtr
        let fn_attrs = tcx.codegen_fn_attrs(def_id);
        !matches!(fn_attrs.inline, InlineAttr::Force { .. })
    }

    pub(crate) fn get_vis_impl_item(
        &self,
        ty: Ty<'tcx>,
        tag: AssocTag,
        name: Symbol,
    ) -> Option<(AssocItem, ty::GenericArgs<'tcx>)> {
        let const_id = self.stack()[0].instance().def_id();
        let tcx = self.tcx();

        // generic args are going to be used below by equating `ty`
        // with the self-type of the found impls
        let ty::Adt(def, _) = ty.kind() else {
            return None;
        };

        if name == sym::empty {
            return None;
        }

        tcx.inherent_impls(def.did()).iter().find_map(move |&impl_id| {
            let item = tcx.associated_items(impl_id).find_by_ident_and_kind(
                tcx,
                Ident::with_dummy_span(name),
                tag,
                def.did(),
            )?;

            if !item.visibility(tcx).is_accessible_from(const_id, tcx) {
                return None;
            }

            let (infcx, param_env) = tcx.infer_ctxt().build_with_typing_env(self.typing_env());
            let ocx = ObligationCtxt::new(&infcx);
            let cause = ObligationCause::dummy();

            let impl_args = infcx.fresh_args_for_item(DUMMY_SP, impl_id);

            let impl_self_ty = tcx.type_of(impl_id).instantiate(tcx, impl_args).skip_norm_wip();

            ocx.eq(&cause, param_env, impl_self_ty, ty).ok()?;

            for (clause, _) in tcx.clauses_of(impl_id).instantiate(tcx, impl_args) {
                let obligation = Obligation::new(
                    tcx,
                    cause.clone(),
                    param_env,
                    ocx.normalize(&cause, param_env, clause),
                );
                ocx.register_obligation(obligation);
            }

            if !ocx.try_evaluate_obligations().no_errors() {
                return None;
            }

            let impl_args = infcx.deeply_resolve_ignoring_regions(impl_args);

            if impl_args.has_infer() {
                return None;
            }

            Some((*item, impl_args))
        })
    }

    /// Get the fields of `variant_def` which are exposed through reflection APIs.
    /// For SemVer reasons, we only expose public fields, and we also sort the fields
    /// by their name.
    ///
    /// **Note**: Fields of the same name from different hygiene contexts are still in
    /// their original order. This is a SemVer hazard!
    pub(super) fn get_reflected_fields(
        &self,
        variant_def: &'tcx VariantDef,
    ) -> Vec<(FieldIdx, &'tcx FieldDef)> {
        let mut sorted_fields = variant_def
            .fields
            .iter_enumerated()
            .filter(|(_idx, field)| field.vis.is_public())
            .collect::<Vec<_>>();
        sorted_fields.sort_by_key(|(_idx, field)| field.name.as_str());

        sorted_fields
    }

    /// Get the variants of `adt_def` which are exposed through reflection APIs.
    /// For SemVer reasons, we sort the variants by their name.
    ///
    /// **Note**: Variants of the same name from different hygiene contexts are still in
    /// their original order. This is a SemVer hazard!
    pub(super) fn get_reflected_variants(
        &self,
        adt_def: AdtDef<'tcx>,
    ) -> Vec<(VariantIdx, &'tcx VariantDef)> {
        let mut sorted_variants = adt_def.variants().iter_enumerated().collect::<Vec<_>>();
        sorted_variants.sort_by_key(|(_idx, variant)| variant.name.as_str());

        sorted_variants
    }

    /// Get the amount of variants on `adt_def` which are exposed through reflection APIs.
    pub(super) fn get_reflected_variants_count(&self, adt_def: AdtDef<'tcx>) -> usize {
        adt_def.variants().iter().count()
    }
}
