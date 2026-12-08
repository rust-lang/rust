//! Experimental support for emitting retags as function calls in generated code.
//!
//! We attempt to retag every argument and return value of a function, and every rvalue
//! of an assignment. The first step to retagging is to generate a [`RetagPlan`], which
//! describes which pointers within the place or operand can be retagged. Then, we traverse
//! the [`RetagPlan`] to emit the calls.

use rustc_abi::{BackendRepr, FieldIdx, FieldsShape, Size, VariantIdx, Variants};
use rustc_ast::Mutability;
use rustc_data_structures::fx::FxIndexMap;
use rustc_data_structures::range_set::RangeSet;
use rustc_middle::mir::interpret::Allocation;
use rustc_middle::mir::{Rvalue, WithRetag};
use rustc_middle::ty::layout::TyAndLayout;
use rustc_middle::ty::{self, Ty};

use crate::common::IntPredicate;
use crate::mir::operand::{OperandRef, OperandRefBuilder, OperandValue};
use crate::mir::place::PlaceRef;
use crate::mir::{FunctionCx, bug};
use crate::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, StaticCodegenMethods,
};
use crate::{RetagFlags, RetagInfo};

pub(crate) fn rvalue_needs_retag(rvalue: &Rvalue<'_>) -> bool {
    // `Ref` has its own internal retagging
    !matches!(rvalue, Rvalue::Ref(..)) && !matches!(rvalue, Rvalue::Use(.., WithRetag::No))
}

/// A description of the pointers within a type that need to be retagged.
#[derive(Debug, Eq, PartialEq)]
enum RetagPlan<V> {
    /// Indicates that a pointer should be retagged.
    EmitRetag(RetagInfo<V>),
    /// Indicates that one or more fields or variants of this type
    /// contain pointers that need to be retagged.
    Recurse { field_plans: Option<RetagFields<V>>, variant_plans: RetagVariants<V> },
}

/// The layout of the fields that need to be retagged.
///
/// This mirrors [`FieldsShape`] but excludes unions,
/// which are never retagged, and primitives, which fall
/// into [`RetagPlan::EmitRetag`].
#[derive(Debug, Eq, PartialEq)]
enum RetagFields<V> {
    /// The fields of an aggregate type
    Arbitrary(FxIndexMap<FieldIdx, RetagPlan<V>>),
    /// The fields of an array type
    Array(Box<RetagPlan<V>>),
}

/// A collection of the variants that need to be retagged,
/// deduplicated by type and layout.
#[derive(Debug, Eq, PartialEq)]
struct RetagVariants<V> {
    /// A mapping from variants to a "representative" variant
    /// with the same contents.
    variants: FxIndexMap<VariantIdx, VariantIdx>,
    /// A mapping from each representative variant to its retag plan.
    plans: FxIndexMap<VariantIdx, RetagPlan<V>>,
    /// A variant with the same layout as every other variant.
    singleton: Option<VariantIdx>,
}

impl<V> RetagVariants<V> {
    fn is_empty(&self) -> bool {
        self.plans.is_empty()
    }

    fn singleton(&self) -> Option<(VariantIdx, &RetagPlan<V>)> {
        self.singleton.map(|ix| (ix, self.assert_plan(ix)))
    }

    fn assert_plan(&self, ix: VariantIdx) -> &RetagPlan<V> {
        self.plans.get(&ix).expect("Missing retag plan for variant")
    }
}

impl<V> Default for RetagVariants<V> {
    fn default() -> Self {
        Self { variants: Default::default(), plans: Default::default(), singleton: None }
    }
}

impl<V> RetagPlan<V> {
    /// A helper function to move a [`RetagPlan`] into a particular field.
    fn for_field(self, ix: FieldIdx) -> Self {
        let mut field_plans = FxIndexMap::default();
        field_plans.insert(ix, self);
        RetagPlan::Recurse {
            field_plans: Some(RetagFields::Arbitrary(field_plans)),
            variant_plans: RetagVariants::default(),
        }
    }
}

impl<'a, 'tcx, V> RetagPlan<V> {
    /// Attempts to create a [`RetagPlan`] for a place or operand with the given layout.
    fn build<Bx: BuilderMethods<'a, 'tcx>>(
        bx: &mut Bx,
        layout: TyAndLayout<'tcx>,
        is_fn_entry: bool,
    ) -> Option<RetagPlan<Bx::Value>> {
        // If the value being retagged is smaller than a pointer, then it can't contain any
        // pointers we need to retag, so we can stop recursion early. This optimization is
        // crucial for ZSTs, because they can contain way more fields than we can ever visit.
        if layout.is_sized() && layout.size < bx.tcx().data_layout.pointer_size() {
            return None;
        }
        // Check the type of this value to see what to do with it (retag, or recurse).
        match layout.ty.kind() {
            &ty::Ref(_, pointee, mt) => {
                let pointee_layout = bx.layout_of(pointee);
                Self::emit_retag(bx, pointee_layout, Some(mt), is_fn_entry)
            }
            &ty::RawPtr(_, _) => None,
            // `Box` needs special handling, since the innermost pointer is what gets retagged, but
            //  the outermost `Box` is what determines the permission that gets created.
            ty::Adt(adt, _) if adt.is_box() => Self::visit_box(bx, layout, is_fn_entry),
            // Skip traversing for everything inside of `MaybeDangling`
            _ if layout.ty.is_like_maybe_dangling() => None,
            _ => Self::walk_value(bx, layout, is_fn_entry),
        }
    }

    /// Recurses through the fields and variants of a value in memory order to create a [`RetagPlan`].
    fn walk_value<Bx: BuilderMethods<'a, 'tcx>>(
        bx: &mut Bx,
        layout: TyAndLayout<'tcx>,
        is_fn_entry: bool,
    ) -> Option<RetagPlan<Bx::Value>> {
        let field_plans = match &layout.fields {
            FieldsShape::Union(_) | FieldsShape::Primitive | FieldsShape::Opaque => None,
            FieldsShape::Arbitrary { .. } => {
                let mut field_plans = FxIndexMap::default();
                for ix in layout.fields.index_by_increasing_offset() {
                    let field_layout = layout.field(bx, ix);
                    if let Some(plan) = Self::build(bx, field_layout, is_fn_entry) {
                        field_plans.insert(FieldIdx::from_usize(ix), plan);
                    }
                }
                (!field_plans.is_empty()).then_some(RetagFields::Arbitrary(field_plans))
            }
            FieldsShape::Array { count, .. } if *count > 0 => {
                let field_layout = layout.field(bx, 0);
                Self::build(bx, field_layout, is_fn_entry)
                    .map(|plan| RetagFields::Array(Box::new(plan)))
            }
            FieldsShape::Array { .. } => None,
        };

        let mut variant_plans = RetagVariants::default();
        match &layout.variants {
            Variants::Opaque => {}
            Variants::Single { .. } | Variants::Empty => {}
            Variants::Multiple { variants, .. } => {
                // If multiple variants have the same fields at the same offsets, then we can emit a
                // single block to retag them. Otherwise, when optimizations are disabled, compilation
                // time is exponentially slower for libraries that heavily use deeply nested enums with
                // many duplicate fields.
                let mut plans_by_layout = FxIndexMap::default();

                for (ix, extra) in variants.iter_enumerated() {
                    let variant_layout = layout.for_variant(bx, ix);
                    let fields = variant_layout
                        .fields
                        .index_by_increasing_offset()
                        .map(|ix| variant_layout.field(bx, ix))
                        .collect::<Vec<_>>();

                    // We deduplicate variants based on the layout of their fields,
                    // and the offset of each field within the variant.
                    let key = (fields, extra);

                    if let Some((repr_ix, _)) = plans_by_layout.get(&key) {
                        // Each variant has a "representative" variant index with the
                        // same layout. The index of this variant identifies its retag plan.
                        variant_plans.variants.insert(ix, *repr_ix);
                        continue;
                    }
                    if let Some(plan) = Self::build(bx, variant_layout, is_fn_entry) {
                        // No other variants that we have visited have this layout.
                        // Insert it into the mapping, making it the representative variant.
                        plans_by_layout.insert(key, (ix, plan));
                        variant_plans.variants.insert(ix, ix);
                    }
                }

                if let Some((_, (ix, _))) = plans_by_layout.first()
                    && variant_plans.variants.len() == variants.len()
                    && plans_by_layout.len() == 1
                {
                    // If every variant has the same type and layout,
                    // then we can treat the enum as equivalent to that
                    // type. For example:
                    // ```
                    // enum Similar<'a, T> {
                    //     A(&'a T),
                    //     B(&'a T),
                    // }
                    // ```
                    // A value of type `Similar` is equivalent to `&'a T` for
                    // the purpose of retagging.
                    variant_plans.singleton = Some(*ix);
                }

                plans_by_layout.drain(..).for_each(|(_, (variant_ix, plan))| {
                    variant_plans.plans.insert(variant_ix, plan);
                });
            }
        }

        (field_plans.is_some() || !variant_plans.is_empty())
            .then(|| RetagPlan::Recurse { field_plans, variant_plans })
    }

    /// Emits a retag for a `Box`.
    fn visit_box<Bx: BuilderMethods<'a, 'tcx>>(
        bx: &mut Bx,
        layout: TyAndLayout<'tcx>,
        is_fn_entry: bool,
    ) -> Option<RetagPlan<Bx::Value>> {
        assert!(layout.ty.is_box());
        assert_eq!(layout.fields.count(), 2, "`Box` must have exactly 2 fields");
        let mut field_plans = FxIndexMap::default();

        // Only retag the inner pointer of a `Box` if it came from the global allocator.
        if layout.ty.is_box_global(bx.tcx()) {
            let boxed_ty = layout.ty.expect_boxed_ty();
            let boxed_layout = bx.layout_of(boxed_ty);
            if let Some(mut plan) = Self::emit_retag(bx, boxed_layout, None, is_fn_entry) {
                // `BoxRaw<T>`
                let unique = layout.field(bx, 0);
                assert_eq!(unique.fields.count(), 2);
                plan = plan.for_field(FieldIdx::ZERO);

                // `NonNull<T>`
                let nonnull = unique.field(bx, 0);
                assert_eq!(nonnull.fields.count(), 1);
                plan = plan.for_field(FieldIdx::ZERO);

                // `*mut T is !null`
                let pattern = nonnull.field(bx, 0);
                let ty::Pat(base, _) = pattern.ty.kind() else {
                    unreachable!("`NonNull` should contain a pattern type")
                };
                assert_eq!(base.builtin_deref(true), Some(boxed_ty));

                field_plans.insert(FieldIdx::ZERO, plan);
            }
        }

        // We always try to retag the second field (the allocator)
        let field_layout = layout.field(bx, 1);
        if let Some(plan) = Self::build(bx, field_layout, is_fn_entry) {
            field_plans.insert(FieldIdx::ONE, plan);
        }

        (!field_plans.is_empty()).then(|| RetagPlan::Recurse {
            field_plans: Some(RetagFields::Arbitrary(field_plans)),
            variant_plans: RetagVariants::default(),
        })
    }

    /// Determines if a pointer needs to be retagged, when it points to
    /// a type with the given layout. Returns `None` for mutable pointers
    /// to types that are entirely covered by `UnsafePinned`, for which retags
    /// are a no-op.
    fn emit_retag<Bx: BuilderMethods<'a, 'tcx>>(
        bx: &mut Bx,
        pointee_layout: TyAndLayout<'tcx>,
        ptr_kind: Option<Mutability>,
        is_fn_entry: bool,
    ) -> Option<RetagPlan<Bx::Value>> {
        let tcx = bx.tcx();
        let retag_opts = tcx.sess.opts.unstable_opts.codegen_emit_retag.unwrap_or_default();

        let pointee_ty = pointee_layout.ty;

        let is_mutable = matches!(ptr_kind, Some(Mutability::Mut) | None);
        let is_unpin = UnsafePinnedRanges::excludes(bx, pointee_ty);
        let is_freeze = UnsafeCellRanges::excludes(bx, pointee_ty);
        let is_box = ptr_kind.is_none();

        // `&mut !Unpin` is not protected
        let is_protected = is_fn_entry && (!is_mutable || is_unpin);

        let pin_ranges = UnsafePinnedRanges::collect(bx, pointee_layout, retag_opts.no_precise_pin);

        if is_mutable {
            // Everything is `UnsafePinned` if the collected ranges
            // cover the entire size of the layout.
            let all_pinned = matches!(
                pin_ranges.as_slice(),
                [(Size::ZERO, size)] if *size == pointee_layout.size,
            );

            // Otherwise, if we can't find any `UnsafePinned`,
            // the type is still might be `!Unpin` or `!UnsafeUnpin`,
            // so we should include the entire range.
            let implicitly_pinned = pin_ranges.is_empty() && !is_unpin;

            if all_pinned || implicitly_pinned {
                return None;
            }
        }

        if is_mutable && !is_unpin {
            return None;
        }

        let im_ranges = UnsafeCellRanges::collect(bx, pointee_layout, retag_opts.no_precise_im);
        let all_im = matches!(
            im_ranges.as_slice(),
            [(Size::ZERO, size)] if *size == pointee_layout.size,
        );

        let pin_layout = Self::alloc_ranges(bx, pin_ranges);

        // If the entire type is covered by `UnsafeCell`, then we can
        // defer to checking if the type is `Freeze` via `RetagFlags`,
        // to avoid allocating a global array.
        let im_layout =
            if all_im { bx.const_null(bx.type_ptr()) } else { Self::alloc_ranges(bx, im_ranges) };

        let mut flags = RetagFlags::empty();
        flags.set(RetagFlags::IS_PROTECTED, is_protected);
        flags.set(RetagFlags::IS_MUTABLE, is_mutable);
        // Even though we have a list of interior mutable ranges,
        // we still need a separate flag for `Freeze` types, for when
        // we retag interior mutable ZSTs.
        flags.set(RetagFlags::IS_FREEZE, is_freeze);
        flags.set(RetagFlags::IS_BOX, is_box);

        Some(RetagPlan::EmitRetag(RetagInfo {
            size: pointee_layout.size,
            im_layout,
            pin_layout,
            flags,
        }))
    }

    /// Creates a pointer to a global static allocation containing adjacent pairs of `u64` bytes,
    /// which indicate the offset and width of a range within the layout of a type. Returns a null
    /// pointer if the list of ranges is empty.
    fn alloc_ranges<Bx: BuilderMethods<'a, 'tcx>>(
        bx: &mut Bx,
        ranges: Vec<(Size, Size)>,
    ) -> Bx::Value {
        let tcx = bx.tcx();
        let data_layout = &tcx.data_layout;

        if ranges.is_empty() {
            return bx.const_null(bx.type_ptr());
        }

        let mut bytes: Vec<u8> = vec![];
        for (start, end) in ranges.iter() {
            bytes.extend_from_slice(&start.bytes().to_ne_bytes());
            bytes.extend_from_slice(&end.bytes().to_ne_bytes());
        }

        let intptr_ty = data_layout.ptr_sized_integer();
        let align = intptr_ty.align(data_layout);

        let alloc = Allocation::from_bytes(&bytes, align, Mutability::Not, ());
        let const_alloc = tcx.mk_const_alloc(alloc);

        // Different IDs are produced, but identical range lists
        // will resolve to the same allocation.
        let alloc_id = tcx.reserve_and_set_memory_alloc(const_alloc);
        let global_alloc = tcx.global_alloc(alloc_id);
        let global_mem = global_alloc.unwrap_memory();

        bx.cx().static_addr_of(global_mem, None)
    }
}

/// A visitor trait for collecting the ranges within a layout that satisfy a given predicate.
trait PerByteTracking<'a, 'tcx, Bx: BuilderMethods<'a, 'tcx>> {
    /// Indicates that we can exclude the range of bytes that contains this type.
    /// This tells us that [`PerByteTracking::contains`] is false for every
    /// field or variant without having to recurse any further into the layout of the type.
    fn excludes(bx: &mut Bx, ty: Ty<'tcx>) -> bool;

    /// Indicates that we should include the range containing this type.
    fn contains(bx: &mut Bx, ty: Ty<'tcx>) -> bool;

    /// Traverses through the layout of a type to find each range satisfying
    /// the predicate.
    ///
    /// If `imprecise` is true, then the entire size of the type will be included,
    /// even if only one of its fields satisfies the predicate.
    fn visit_layout(
        bx: &mut Bx,
        offset: Size,
        ranges: &mut RangeSet<Size>,
        layout: TyAndLayout<'tcx>,
        imprecise: bool,
    ) {
        if layout.is_zst() {
            return;
        }

        if Self::excludes(bx, layout.ty) {
            return;
        }

        if imprecise {
            return ranges.add_range(offset, layout.size);
        }

        let union_or_primitive =
            matches!(layout.fields, FieldsShape::Union(..) | FieldsShape::Primitive);
        let has_multiple_variants = matches!(layout.variants, Variants::Multiple { .. });

        if Self::contains(bx, layout.ty) || union_or_primitive || has_multiple_variants {
            ranges.add_range(offset, layout.size);
        } else {
            // We know at this point that we have an array or an arbitrary layout.
            for ix in layout.fields.index_by_increasing_offset() {
                // We need to find the offset for this field relative
                // to the entire type, not just the current aggregate
                // that we are visiting here.
                let field_offset = layout.fields.offset(ix);
                let layout_offset = field_offset + offset;

                let field = layout.field(bx, ix);
                Self::visit_layout(bx, layout_offset, ranges, field, imprecise);
            }
        }
    }
    /// Collects the ranges within a type that satisfy the given predicate.
    fn collect(bx: &mut Bx, layout: TyAndLayout<'tcx>, imprecise: bool) -> Vec<(Size, Size)> {
        let mut ranges = RangeSet::<Size>::new();
        Self::visit_layout(bx, Size::ZERO, &mut ranges, layout, imprecise);
        ranges.0
    }
}

/// Collects the ranges within a type that are covered by `UnsafeCell`.
struct UnsafeCellRanges;

impl<'a, 'tcx, Bx: BuilderMethods<'a, 'tcx>> PerByteTracking<'a, 'tcx, Bx> for UnsafeCellRanges {
    fn excludes(bx: &mut Bx, ty: Ty<'tcx>) -> bool {
        ty.is_freeze(bx.tcx(), bx.typing_env())
    }

    fn contains(bx: &mut Bx, ty: Ty<'tcx>) -> bool {
        let tcx = bx.tcx();
        match ty.kind() {
            ty::Adt(adt, _) => Some(adt.did()) == tcx.lang_items().unsafe_cell_type(),
            _ => false,
        }
    }
}

/// Collects the ranges within a type that are covered by `UnsafePinned`.
struct UnsafePinnedRanges;

impl<'a, 'tcx, Bx: BuilderMethods<'a, 'tcx>> PerByteTracking<'a, 'tcx, Bx> for UnsafePinnedRanges {
    fn excludes(bx: &mut Bx, ty: Ty<'tcx>) -> bool {
        ty.is_unpin(bx.tcx(), bx.typing_env()) && ty.is_unsafe_unpin(bx.tcx(), bx.typing_env())
    }

    fn contains(bx: &mut Bx, ty: Ty<'tcx>) -> bool {
        let tcx = bx.tcx();
        match ty.kind() {
            ty::Adt(adt, _) => Some(adt.did()) == tcx.lang_items().unsafe_pinned_type(),
            _ => false,
        }
    }
}

impl<'a, 'tcx, Bx: BuilderMethods<'a, 'tcx>> FunctionCx<'a, 'tcx, Bx> {
    /// Retags the pointers within an [`OperandRef`].
    pub(crate) fn codegen_retag_operand(
        &mut self,
        bx: &mut Bx,
        operand: OperandRef<'tcx, Bx::Value>,
        is_fn_entry: bool,
    ) -> OperandRef<'tcx, Bx::Value> {
        if let OperandValue::Ref(place_ref) = operand.val {
            let place_ref = place_ref.with_type(operand.layout);
            self.codegen_retag_place(bx, place_ref, is_fn_entry);
        } else if let Some(plan) = RetagPlan::<Bx::Value>::build(bx, operand.layout, is_fn_entry) {
            let mut builder = OperandRefBuilder::from_existing(operand);
            self.retag_operand(bx, &plan, operand, &mut builder, Size::ZERO);
            return builder.build(bx.cx());
        }
        operand
    }

    /// Retags the pointers within a [`PlaceRef`].
    pub(crate) fn codegen_retag_place(
        &mut self,
        bx: &mut Bx,
        place_ref: PlaceRef<'tcx, Bx::Value>,
        is_fn_entry: bool,
    ) {
        if let Some(plan) = RetagPlan::<Bx::Value>::build(bx, place_ref.layout, is_fn_entry) {
            self.retag_place(bx, &plan, place_ref);
        }
    }

    fn retag_operand(
        &mut self,
        bx: &mut Bx,
        plan: &RetagPlan<Bx::Value>,
        curr_operand: OperandRef<'tcx, Bx::Value>,
        builder: &mut OperandRefBuilder<'tcx, Bx::Value>,
        offset: Size,
    ) {
        match plan {
            RetagPlan::EmitRetag(info) => {
                let (pointer, _) = curr_operand.val.pointer_parts();
                let retagged_pointer = bx.retag_reg(pointer, info);
                builder.replace(offset, retagged_pointer);
            }
            RetagPlan::Recurse { field_plans, variant_plans } => {
                let layout = curr_operand.layout;
                if let Some(plans) = field_plans {
                    let mut retag_field =
                        |bx: &mut Bx, ix: FieldIdx, plan: &RetagPlan<Bx::Value>| {
                            let inner_offset = layout.fields.offset(ix.as_usize());
                            let field_offset = offset + inner_offset;

                            let field_layout = curr_operand.layout.field(bx, ix.index());
                            assert!(
                                field_layout.is_ssa_standalone(),
                                "`repr(simd)` vectors should be retagged indirectly."
                            );

                            let field_operand = curr_operand.extract_field(self, bx, ix.as_usize());
                            self.retag_operand(bx, plan, field_operand, builder, field_offset);
                        };

                    let needs_indirection = matches!(
                        curr_operand.layout.backend_repr,
                        BackendRepr::SimdVector { .. } | BackendRepr::SimdScalableVector { .. }
                    );
                    match plans {
                        RetagFields::Arbitrary(field_plans) => {
                            if needs_indirection {
                                // We cannot project into one or more of the fields of this type,
                                // (because a field is `repr(simd)`), so we need to move it
                                // into a temporary place before retagging it.
                                update_in_place(bx, curr_operand, builder, offset, |bx, place| {
                                    for (ix, plan) in field_plans {
                                        let field_place = place.project_field(bx, ix.as_usize());
                                        self.retag_place(bx, plan, field_place);
                                    }
                                });
                            } else {
                                for (ix, plan) in field_plans {
                                    retag_field(bx, *ix, plan);
                                }
                            }
                        }
                        RetagFields::Array(plan) => {
                            let FieldsShape::Array { count, .. } = layout.fields else {
                                bug!("Expected `FieldsShape::Array` but found {:?}", layout.fields);
                            };
                            if needs_indirection {
                                update_in_place(bx, curr_operand, builder, offset, |bx, place| {
                                    for ix in 0..count as usize {
                                        let field_place = place.project_field(bx, ix);
                                        self.retag_place(bx, plan, field_place);
                                    }
                                });
                            } else {
                                for idx in 0..count {
                                    let idx = FieldIdx::from_usize(idx as usize);
                                    retag_field(bx, idx, plan)
                                }
                            }
                        }
                    }
                }

                if !variant_plans.is_empty() {
                    if let Some((ix, singleton_plan)) = variant_plans.singleton() {
                        // Every single variant has the same layout, so skip branching.
                        let mut singleton_op = curr_operand;
                        singleton_op.layout = curr_operand.layout.for_variant(bx, ix);
                        self.retag_operand(bx, singleton_plan, singleton_op, builder, offset);
                        return;
                    }

                    // If the value of the discriminant is a constant, then
                    // we can downcast and retag that variant directly (if
                    // it needs to be retagged at all).
                    let discr_ty = layout.ty.discriminant_ty(bx.tcx());
                    let discr_val = curr_operand.codegen_get_discr(self, bx, discr_ty);

                    if let Some(val) = bx.const_to_opt_u128(discr_val, false) {
                        for (ix, repr_ix) in variant_plans.variants.iter() {
                            // Retag if we have a matching discriminant.
                            if let Some(discr) = layout.ty.discriminant_for_variant(bx.tcx(), *ix)
                                && discr.val == val
                            {
                                let mut variant_op = curr_operand;
                                variant_op.layout = curr_operand.layout.for_variant(bx, *ix);
                                let variant_plan = variant_plans.assert_plan(*repr_ix);
                                self.retag_operand(bx, variant_plan, variant_op, builder, offset);
                            }
                        }
                    } else {
                        update_in_place(bx, curr_operand, builder, offset, |bx, place| {
                            self.retag_variants(bx, place, discr_val, variant_plans)
                        });
                    }
                }
            }
        }
    }

    fn retag_place(
        &mut self,
        bx: &mut Bx,
        plan: &RetagPlan<Bx::Value>,
        place: PlaceRef<'tcx, Bx::Value>,
    ) {
        match plan {
            RetagPlan::EmitRetag(info) => {
                bx.retag_mem(place.val.llval, info);
            }
            RetagPlan::Recurse { field_plans, variant_plans } => {
                if let Some(field_plans) = field_plans {
                    let mut retag_field = |ix: FieldIdx, plan: &RetagPlan<Bx::Value>| {
                        let field_place = place.project_field(bx, ix.as_usize());
                        self.retag_place(bx, plan, field_place);
                    };
                    match field_plans {
                        RetagFields::Arbitrary(fields) => {
                            for (ix, plan) in fields {
                                retag_field(*ix, plan);
                            }
                        }
                        RetagFields::Array(plan) => {
                            let FieldsShape::Array { count, .. } = place.layout.fields else {
                                bug!(
                                    "Expected `FieldsShape::Array` but found {:?}",
                                    place.layout.fields
                                );
                            };
                            const MIN_LOOP: u64 = 2;
                            if count > MIN_LOOP {
                                // When an array of N references needs to be retagged (e.g. `[&T; N]`),
                                // it is more efficient to emit a loop for large values of N than
                                // to emit N retags in succession. We only do this for N > 2, which is
                                // chosen somewhat arbitrarily, so that both aggregates and arrays with
                                // few references will have the same behavior.
                                within_loop(bx, count, |bx: &mut Bx, ix: Bx::Value| {
                                    let field_place = place.project_index(bx, ix);
                                    self.retag_place(bx, plan, field_place);
                                });
                            } else {
                                for ix in 0..(count as usize) {
                                    let field_place = place.project_field(bx, ix);
                                    self.retag_place(bx, plan, field_place);
                                }
                            }
                        }
                    }
                }
                if !variant_plans.is_empty() {
                    // Every single variant has the same layout, so skip branching.
                    if let Some((ix, singleton_plan)) = variant_plans.singleton() {
                        let singleton_place = place.project_downcast(bx, ix);
                        return self.retag_place(bx, singleton_plan, singleton_place);
                    } else {
                        let operand = bx.load_operand(place);
                        let discr_ty = place.layout.ty.discriminant_ty(bx.tcx());
                        let discr_val = operand.codegen_get_discr(self, bx, discr_ty);
                        self.retag_variants(bx, place, discr_val, variant_plans);
                    }
                }
            }
        }
    }

    /// Retags each variant of a [`PlaceRef`] with the given discriminant.
    fn retag_variants(
        &mut self,
        bx: &mut Bx,
        place: PlaceRef<'tcx, Bx::Value>,
        discr: Bx::Value,
        variant_plans: &RetagVariants<Bx::Value>,
    ) {
        let layout = place.layout;

        let root_block = bx.llbb();
        let join_block = bx.append_sibling_block("retag_join");

        let mut variant_blocks = FxIndexMap::<VariantIdx, Bx::BasicBlock>::default();
        for (repr_ix, plan) in variant_plans.plans.iter() {
            let variant_block = bx.append_sibling_block("retag_variant");
            bx.switch_to_block(variant_block);

            let variant_place = place.project_downcast(bx, *repr_ix);
            self.retag_place(bx, plan, variant_place);

            bx.br(join_block);
            variant_blocks.insert(*repr_ix, variant_block);
        }

        let cases: Vec<(u128, Bx::BasicBlock)> = variant_plans
            .variants
            .iter()
            .map(|(ix, repr_ix)| {
                let variant_discr = layout.ty.discriminant_for_variant(bx.tcx(), *ix);
                let variant_discr_val = variant_discr.expect("Invalid variant index.").val;
                let block = variant_blocks.get(repr_ix).expect("Missing retag plan for variant.");
                (variant_discr_val, *block)
            })
            .collect();

        assert!(!cases.is_empty(), "At least one variant should have required a retag.");
        bx.switch_to_block(root_block);
        bx.switch(discr, join_block, cases.into_iter());
        bx.switch_to_block(join_block);
    }
}

/// Stores an operand into a temporary place, passing the place to the closure.
fn update_in_place<'a, 'tcx, F, Bx: BuilderMethods<'a, 'tcx>>(
    bx: &mut Bx,
    operand: OperandRef<'tcx, Bx::Value>,
    builder: &mut OperandRefBuilder<'tcx, Bx::Value>,
    offset: Size,
    mut f: F,
) where
    F: FnMut(&mut Bx, PlaceRef<'tcx, Bx::Value>),
{
    let scratch = PlaceRef::alloca(bx, operand.layout);

    scratch.storage_live(bx);
    operand.store_with_annotation(bx, scratch);

    f(bx, scratch);

    let updated_op = bx.load_operand(scratch);
    scratch.storage_dead(bx);

    match updated_op.val {
        OperandValue::ZeroSized | OperandValue::Ref(_) => {
            bug!("this layout should have been handled elsewhere")
        }
        OperandValue::Immediate(imm) => builder.replace(offset, imm),
        OperandValue::Pair(fst, snd) => {
            assert_eq!(offset, Size::ZERO);
            // Any nonzero-offset will be inserted into the
            // second field of the scalar pair.
            builder.replace(Size::ZERO, fst);
            builder.replace(Size::from_bytes(1), snd)
        }
    }
}

/// Creates a simple loop, iterating the specified number of times.
/// The dynamic value of the loop counter is passed as an argument
/// to the closure.
fn within_loop<'a, 'tcx, F, Bx: BuilderMethods<'a, 'tcx>>(bx: &mut Bx, max_iter: u64, mut op: F)
where
    F: FnMut(&mut Bx, Bx::Value),
{
    // Avoid emitting a no-op loop
    if max_iter == 0 {
        return;
    }

    // Initialize the loop counter to zero.
    let counter_layout = bx.layout_of(bx.tcx().types.usize);
    let counter_alloca = PlaceRef::alloca(bx, counter_layout);
    counter_alloca.storage_live(bx);
    bx.store_to_place(bx.const_usize(0), counter_alloca.val);

    // Jump to a new block for the body of the loop.
    let loop_body = bx.append_sibling_block("retag_loop");
    bx.br(loop_body);

    bx.switch_to_block(loop_body);

    // Load the value of the counter, and pass it to the closure.
    let curr_count = bx.load_from_place(bx.type_isize(), counter_alloca.val);
    op(bx, curr_count);

    let next_count = bx.unchecked_uadd(curr_count, bx.const_usize(1));
    bx.store_to_place(next_count, counter_alloca.val);

    // If the next count is equal to the maximum number of
    // iterations, then exit the loop.
    let max_count = bx.const_usize(max_iter);
    let loop_exit = bx.append_sibling_block("retag_loop_exit");
    let should_exit_loop = bx.icmp(IntPredicate::IntEQ, next_count, max_count);
    bx.cond_br(should_exit_loop, loop_exit, loop_body);

    bx.switch_to_block(loop_exit);
    counter_alloca.storage_dead(bx);
}
