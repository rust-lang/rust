//! `#[rustc_ptrauth_c_discriminator(N)]`: code addresses that a static holds in C's encoding.
//!
//! Rust signs a function pointer with the discriminator of the function it points to. C signs a
//! code address with the discriminator of the type of the slot holding it. For example 0 for a
//! `void *`. For a slot in a static whose type differs from the function's type,
//! `#[rustc_ptrauth_c_discriminator(N)]` makes the static's initializer sign the code address in
//! that slot with `N`. It can be placed on:
//!
//! - a field, it applies to that field in every static whose type contains it;
//! - a static, it applies to the static itself, which must be a pointer, a pointer-sized integer,
//! or an array of them.
//!
//! Note: only the static's initializer is affected, and only its own allocation, fields inside
//! enums are excluded. A code address behind a reference lives in another allocation. The offset
//! of a field inside an enum depends on the variant. Those two cases keep the discriminator of its
//! function: convert it with `core::intrinsics::ptrauth_c_cast` instead.

use rustc_abi::{BackendRepr, FieldsShape, HasDataLayout, Primitive, Size};
use rustc_attr_ir::find_attr;
use rustc_hir::def_id::DefId;

use crate::ty::layout::{LayoutCx, TyAndLayout};
use crate::ty::{self, Instance, Ty, TyCtxt};

/// A misplaced `#[rustc_ptrauth_c_discriminator]`.
#[derive(Debug)]
pub enum PtrauthCDiscriminatorError<'tcx> {
    /// On a static whose type is not a slot or an array of slots.
    StaticNotSlot { ty: Ty<'tcx> },
    /// On a field whose type is not a slot or an array of slots.
    FieldNotSlot { field: DefId, ty: Ty<'tcx> },
    /// Two marked fields of a union overlap with different discriminators.
    Conflict { offset: Size },
}

/// Returns the sorted pairs of offsets and discriminators. The offset points to the slots in the
/// allocation of the static `static_def_id` that were marked with
/// `#[rustc_ptrauth_c_discriminator(N)]` attribute. The discriminator is the valuce of `N` passed
/// to the attribute.
pub fn ptrauth_c_discriminator_slots<'tcx>(
    tcx: TyCtxt<'tcx>,
    static_def_id: DefId,
) -> Result<Vec<(Size, u16)>, PtrauthCDiscriminatorError<'tcx>> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let ty = Instance::mono(tcx, static_def_id).ty(tcx, typing_env);
    let Ok(layout) = tcx.layout_of(typing_env.as_query_input(ty)) else {
        return Ok(Vec::new());
    };
    let cx = LayoutCx::new(tcx, typing_env);

    let mut slots = Vec::new();
    if let Some(discriminator) = marked_discriminator(tcx, static_def_id) {
        if !collect_marked(tcx, &cx, layout, Size::ZERO, discriminator, &mut slots) {
            return Err(PtrauthCDiscriminatorError::StaticNotSlot { ty });
        }
        return Ok(slots);
    }

    collect_fields(tcx, &cx, layout, Size::ZERO, &mut slots)?;
    slots.sort_by_key(|&(offset, _)| offset);
    slots.dedup();
    if let Some(w) = slots.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(PtrauthCDiscriminatorError::Conflict { offset: w[0].0 });
    }
    Ok(slots)
}

/// The discriminator for a field or a static marked with the attribute.
fn marked_discriminator(tcx: TyCtxt<'_>, def_id: DefId) -> Option<u16> {
    find_attr!(tcx, def_id, PtrauthCDiscriminator { discriminator } => *discriminator)
}

/// True if `layout` is a slot: a pointer, or an integer of pointer size.
fn is_slot<'tcx>(tcx: TyCtxt<'tcx>, layout: TyAndLayout<'tcx>) -> bool {
    match layout.backend_repr {
        BackendRepr::Scalar(scalar) => {
            matches!(scalar.primitive(), Primitive::Pointer(_) | Primitive::Int(..))
                && scalar.size(&tcx) == tcx.data_layout().pointer_size()
        }
        _ => false,
    }
}

/// Records the slots of a marked value at `base`: the value itself if it is a single slot, or the
/// elements of an array of slots. Returns `false` if none recorded.
fn collect_marked<'tcx>(
    tcx: TyCtxt<'tcx>,
    cx: &LayoutCx<'tcx>,
    layout: TyAndLayout<'tcx>,
    base: Size,
    discriminator: u16,
    slots: &mut Vec<(Size, u16)>,
) -> bool {
    if is_slot(tcx, layout) {
        slots.push((base, discriminator));
        return true;
    }
    if let ty::Array(..) = layout.ty.kind()
        && let FieldsShape::Array { stride, count } = layout.fields
    {
        let mut element = Vec::new();
        if !collect_marked(tcx, cx, layout.field(cx, 0), Size::ZERO, discriminator, &mut element) {
            return false;
        }
        repeat(&element, base, stride, count, slots);
        return true;
    }
    false
}

/// Records the slots of the marked fields in a value of type `layout` at `base`. Walks struct,
/// union and tuple fields and array elements. Errors if a marked field is not a slot or an array
/// of slots.
fn collect_fields<'tcx>(
    tcx: TyCtxt<'tcx>,
    cx: &LayoutCx<'tcx>,
    layout: TyAndLayout<'tcx>,
    base: Size,
    slots: &mut Vec<(Size, u16)>,
) -> Result<(), PtrauthCDiscriminatorError<'tcx>> {
    match layout.ty.kind() {
        ty::Adt(def, _) if def.is_struct() || def.is_union() => {
            for (idx, field) in def.non_enum_variant().fields.iter_enumerated() {
                let field_layout = layout.field(cx, idx.as_usize());
                let offset = base + layout.fields.offset(idx.as_usize());
                if let Some(discriminator) = marked_discriminator(tcx, field.did) {
                    if !collect_marked(tcx, cx, field_layout, offset, discriminator, slots) {
                        return Err(PtrauthCDiscriminatorError::FieldNotSlot {
                            field: field.did,
                            ty: field_layout.ty,
                        });
                    }
                } else {
                    collect_fields(tcx, cx, field_layout, offset, slots)?;
                }
            }
        }
        ty::Array(..) => {
            if let FieldsShape::Array { stride, count } = layout.fields {
                let mut element = Vec::new();
                collect_fields(tcx, cx, layout.field(cx, 0), Size::ZERO, &mut element)?;
                repeat(&element, base, stride, count, slots);
            }
        }
        ty::Tuple(..) => {
            for idx in 0..layout.fields.count() {
                let offset = base + layout.fields.offset(idx);
                collect_fields(tcx, cx, layout.field(cx, idx), offset, slots)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Helper for arrays, records the slots of one array `element` and repeats it `count` times.
fn repeat(
    element: &[(Size, u16)],
    base: Size,
    stride: Size,
    count: u64,
    slots: &mut Vec<(Size, u16)>,
) {
    if element.is_empty() {
        return;
    }
    for i in 0..count {
        for &(offset, discriminator) in element {
            slots.push((base + stride * i + offset, discriminator));
        }
    }
}
