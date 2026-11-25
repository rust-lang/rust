use rustc_abi::FieldIdx;
use rustc_infer::infer::TyCtxtInferExt;
use rustc_infer::traits::ObligationCause;
use rustc_middle::ty::layout::{HasTyCtxt, HasTypingEnv};
use rustc_middle::ty::{
    self, AssocItem, AssocTag, Const, ConstKind, GenericArgKind, GenericArgs, Region, Ty,
    TypeVisitableExt,
};
use rustc_span::{Ident, Symbol, bug, span_bug, sym};
use rustc_trait_selection::traits::ObligationCtxt;

use crate::const_eval::CompileTimeMachine;
use crate::interpret::{
    CtfeProvenance, InterpCx, InterpResult, MPlaceTy, Projectable, Writeable, interp_ok,
};

impl<'tcx> InterpCx<'tcx, CompileTimeMachine<'tcx>> {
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

    pub(crate) fn get_vis_impl_itm(
        &self,
        ty: Ty<'tcx>,
        tag: AssocTag,
        name: Symbol,
    ) -> Option<&AssocItem> {
        let const_id = self.stack()[0].instance().def_id(); // the def id of the const block
        let tcx = self.tcx();

        let (infcx, _param_env) = self.tcx.infer_ctxt().build_with_typing_env(self.typing_env());
        let ocx = ObligationCtxt::new(&infcx);
        let cause = ObligationCause::dummy();

        match ty.kind() {
            ty::Adt(def, _args) => tcx
                .inherent_impls(def.did())
                .iter()
                .filter(|&&did| {
                    let param_env = tcx.param_env(did);
                    ocx.deeply_normalize(&cause, param_env, tcx.type_of(did).instantiate_identity())
                        .is_ok_and(|self_ty| !self_ty.has_param() && self_ty == ty)
                })
                .filter_map(|&did| {
                    tcx.associated_items(did).find_by_ident_and_kind(
                        tcx,
                        Ident::with_dummy_span(name),
                        tag,
                        did,
                    )
                })
                .find(|itm| itm.visibility(tcx).is_accessible_from(const_id, tcx)),
            _ => None,
        }
    }
}
