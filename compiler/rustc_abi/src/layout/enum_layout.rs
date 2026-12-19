use std::ops::Deref;
use std::range::{RangeFrom, RangeInclusive, RangeToInclusive};
use std::{cmp, fmt, iter};

use rustc_index::Idx;
use tracing::trace;

use super::{LayoutCalculator, LayoutCalculatorError, LayoutCalculatorResult, absent};
use crate::{
    Align, BackendRepr, ExposeNiches, FieldsShape, HasDataLayout, IndexSlice, IndexVec, Integer,
    LayoutData, Niche, Primitive, ReprOptions, Scalar, Signedness, Size, StructKind, TagEncoding,
    TargetDataLayout, VariantLayout, Variants, WrappingRange,
};

pub(super) fn layout_of_enum<'a, Cx: HasDataLayout, FieldIdx, VariantIdx, F>(
    calculator: &LayoutCalculator<Cx>,
    repr: &ReprOptions,
    variants: &IndexSlice<VariantIdx, IndexVec<FieldIdx, F>>,
    discr_range_of_repr: impl Fn(RangeFrom<i128>, RangeToInclusive<u128>) -> (Integer, Signedness),
    discriminants: impl Iterator<Item = (VariantIdx, u128)>,
) -> LayoutCalculatorResult<FieldIdx, VariantIdx, F>
where
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    let dl = calculator.cx.data_layout();
    // bail if the enum has an incoherent repr that cannot be computed
    if repr.packed() {
        return Err(LayoutCalculatorError::ReprConflict);
    }

    let niche_filling_layout = calculate_niche_filling_layout(calculator, repr, variants);

    let tagged_layout =
        calculate_tagged_layout(calculator, repr, variants, discr_range_of_repr, discriminants)?;

    let Some(nl) = niche_filling_layout else {
        return Ok(tagged_layout);
    };

    // Pick the smaller layout; otherwise,
    // pick the layout with the larger niche; otherwise,
    // pick tagged as it has simpler codegen.
    use cmp::Ordering::*;
    let niche_size =
        |l: &LayoutData<FieldIdx, VariantIdx>| l.largest_niche.map_or(0, |n| n.available(dl));
    let best_layout = match (
        tagged_layout.size.cmp(&nl.size),
        niche_size(&tagged_layout).cmp(&niche_size(&nl)),
    ) {
        (Greater, _) => nl,
        (Equal, Less) => nl,
        _ => tagged_layout,
    };

    Ok(best_layout)
}

struct CommonPrimitive {
    primitive: Primitive,
    offset: Size,
    initialized_in_all_variants: bool,
}

fn calculate_common_primitive<'a, VariantIdx, FieldIdx, F>(
    dl: &TargetDataLayout,
    layout_variants: &IndexSlice<VariantIdx, VariantLayout<FieldIdx>>,
    variants: &IndexSlice<VariantIdx, IndexVec<FieldIdx, F>>,
) -> Option<CommonPrimitive>
where
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    // Try to use a ScalarPair for all tagged enums.
    // That's possible only if we can find a common primitive type for all variants.
    let mut common_prim = None;
    let mut initialized_in_all_variants = true;
    for (field_layouts, layout_variant) in iter::zip(variants, layout_variants) {
        // We skip *all* ZST here and later check if we are good in terms of alignment.
        // This lets us handle some cases involving aligned ZST.
        let mut fields =
            iter::zip(field_layouts, &layout_variant.field_offsets).filter(|p| !p.0.is_zst());
        let (field, offset) = match (fields.next(), fields.next()) {
            (None, None) => {
                initialized_in_all_variants = false;
                continue;
            }
            (Some(pair), None) => pair,
            _ => {
                return None;
            }
        };
        let prim = match field.backend_repr {
            BackendRepr::Scalar(scalar) => {
                initialized_in_all_variants &= matches!(scalar, Scalar::Initialized { .. });
                scalar.primitive()
            }
            _ => {
                return None;
            }
        };
        if let Some((old_prim, common_offset)) = common_prim {
            // All variants must be at the same offset
            if offset != common_offset {
                return None;
            }
            // This is pretty conservative. We could go fancier
            // by realising that (u8, u8) could just cohabit with
            // u16 or even u32.
            let new_prim = match (old_prim, prim) {
                // Allow all identical primitives.
                (x, y) if x == y => x,
                // Allow integers of the same size with differing signedness.
                // We arbitrarily choose the signedness of the first variant.
                (p @ Primitive::Int(x, _), Primitive::Int(y, _)) if x == y => p,
                // Allow booleans to unify with integers of size 1
                (p @ Primitive::Int(Integer::I8, _), Primitive::Bool)
                | (Primitive::Bool, p @ Primitive::Int(Integer::I8, _)) => p,
                // Allow integers mixed with pointers of the same layout.
                // We must represent this using a pointer, to avoid
                // roundtripping pointers through ptrtoint/inttoptr.
                (p @ Primitive::Pointer(_), i @ Primitive::Int(..))
                | (i @ Primitive::Int(..), p @ Primitive::Pointer(_))
                    if p.size(dl) == i.size(dl) && p.default_align(dl) == i.default_align(dl) =>
                {
                    p
                }
                _ => {
                    return None;
                }
            };
            // We may be updating the primitive here, for example from int->ptr.
            common_prim = Some((new_prim, common_offset));
        } else {
            common_prim = Some((prim, offset));
        }
    }
    common_prim.map(|(primitive, offset)| CommonPrimitive {
        primitive,
        offset: *offset,
        initialized_in_all_variants,
    })
}

fn scalar_pair_repr<'a, Cx, VariantIdx, FieldIdx, F>(
    calculator: &LayoutCalculator<Cx>,
    layout_variants: &IndexSlice<VariantIdx, VariantLayout<FieldIdx>>,
    variants: &IndexSlice<VariantIdx, IndexVec<FieldIdx, F>>,
    size: Size,
    align: Align,
    tag: Scalar,
) -> Option<BackendRepr>
where
    Cx: HasDataLayout,
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    let CommonPrimitive { primitive, offset, initialized_in_all_variants } =
        calculate_common_primitive(calculator.cx.data_layout(), layout_variants, variants)?;
    let prim_scalar = if initialized_in_all_variants {
        let size = primitive.size(calculator.cx.data_layout());
        assert!(size.bits() <= 128);
        Scalar::Initialized { value: primitive, valid_range: WrappingRange::full(size) }
    } else {
        // Common prim might be uninit.
        Scalar::Union { value: primitive }
    };
    let pair = LayoutData::<FieldIdx, VariantIdx>::scalar_pair(&calculator.cx, tag, prim_scalar);
    let pair_offsets = match pair.fields {
        FieldsShape::Arbitrary { ref offsets, ref in_memory_order } => {
            assert_eq!(in_memory_order.raw, [FieldIdx::new(0), FieldIdx::new(1)]);
            offsets
        }
        _ => panic!("encountered a non-arbitrary layout during enum layout"),
    };
    if pair_offsets[FieldIdx::new(0)] == Size::ZERO
        && pair_offsets[FieldIdx::new(1)] == offset
        && align == pair.align
        && size == pair.size
    {
        // We can use `ScalarPair` only when it matches our
        // already computed layout (including `#[repr(C)]`).
        Some(pair.backend_repr)
    } else {
        None
    }
}

fn calculate_tagged_abi<'a, Cx, VariantIdx, FieldIdx, F>(
    calculator: &LayoutCalculator<Cx>,
    layout_variants: &IndexSlice<VariantIdx, VariantLayout<FieldIdx>>,
    variants: &IndexSlice<VariantIdx, IndexVec<FieldIdx, F>>,
    size: Size,
    align: Align,
    tag: Scalar,
) -> BackendRepr
where
    Cx: HasDataLayout,
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    if tag.size(calculator.cx.data_layout()) == size {
        // Make sure we only use scalar layout when the enum is entirely its
        // own tag (i.e. it has no padding nor any non-ZST variant fields).
        BackendRepr::Scalar(tag)
    } else if let Some(repr) =
        scalar_pair_repr(calculator, layout_variants, variants, size, align, tag)
    {
        repr
    } else {
        BackendRepr::Memory { sized: true }
    }
}

fn sanity_check_ity(dl: &TargetDataLayout, repr: &ReprOptions, min_ity: Integer) {
    let typeck_ity = Integer::from_attr(dl, repr.discr_type());
    if typeck_ity < min_ity {
        // It is a bug if Layout decided on a greater discriminant size than typeck for
        // some reason at this point (based on values discriminant can take on). Mostly
        // because this discriminant will be loaded, and then stored into variable of
        // type calculated by typeck. Consider such case (a bug): typeck decided on
        // byte-sized discriminant, but layout thinks we need a 16-bit to store all
        // discriminant values. That would be a bug, because then, in codegen, in order
        // to store this 16-bit discriminant into 8-bit sized temporary some of the
        // space necessary to represent would have to be discarded (or layout is wrong
        // on thinking it needs 16 bits)
        panic!(
            "layout decided on a larger discriminant type ({min_ity:?}) than typeck ({typeck_ity:?})"
        );
    }
}

fn calculate_tagged_min_ity(
    repr: &ReprOptions,
    necessary_discriminants: &[u128],
    discr_size: Size,
    discr_range_of_repr: impl Fn(RangeFrom<i128>, RangeToInclusive<u128>) -> (Integer, Signedness),
) -> (Integer, Signedness) {
    // When picking the integer to use, we respect how the discriminants were written
    // in the original rust code, rather than looking only at the bit pattern.
    let (min_negative, max_positive): (i128, u128) = if repr.discr_type().signedness().is_signed() {
        necessary_discriminants.iter().copied().map(|val| discr_size.sign_extend(val)).fold(
            (0_i128, 0_u128),
            |(min, max), val| {
                if let Ok(val) = u128::try_from(val) {
                    (min, max.max(val))
                } else {
                    (min.min(val), max)
                }
            },
        )
    } else {
        // We might have no inhabited variants, so pretend there's at least one.
        (0, necessary_discriminants.iter().copied().max().unwrap_or(0))
    };
    trace!(?min_negative, ?max_positive);

    // Integer::discr_range_of_repr(tcx, ty, &repr, min, max);
    discr_range_of_repr(RangeFrom { start: min_negative }, RangeToInclusive { last: max_positive })
}

fn finalize_tag_and_patch_variants<FieldIdx, VariantIdx>(
    dl: &TargetDataLayout,
    repr: &ReprOptions,
    min_ity: Integer,
    start_align: Align,
    signedness: Signedness,
    necessary_discriminants: Vec<u128>,
    layout_variants: &mut IndexSlice<VariantIdx, VariantLayout<FieldIdx>>,
    variants_info: &mut IndexSlice<VariantIdx, VariantLayoutInfo>,
) -> Scalar
where
    FieldIdx: Idx,
    VariantIdx: Idx,
{
    sanity_check_ity(dl, repr, min_ity);
    // It is fine to make discr type however large (as an optimisation)
    // after this point – we’ll just truncate the value we load in codegen.

    // Check to see if we should use a different type for the
    // discriminant. We can safely use a type with the same size
    // as the alignment of the first field of each variant.
    // We increase the size of the discriminant to avoid LLVM copying
    // padding when it doesn't need to. This normally causes unaligned
    // load/stores and excessive memcpy/memset operations. By using a
    // bigger integer size, LLVM can be sure about its contents and
    // won't be so conservative.

    // Use the initial field alignment
    let ity = if repr.c() {
        min_ity
    } else if let Some(ity) = repr.int {
        Integer::from_attr(dl, ity)
    } else {
        Integer::for_align(dl, start_align)
            .unwrap_or(min_ity)
            // If the alignment is not larger than the chosen discriminant size,
            // don't use the alignment as the final size.
            .max(min_ity)
    };

    // If the alignment is not larger than the chosen discriminant size,
    // don't use the alignment as the final size.
    if ity > min_ity {
        // Patch up the variants' first few fields.
        let old_ity_size = min_ity.size();
        let new_ity_size = ity.size();
        for (variant_idx, variant) in layout_variants.iter_enumerated_mut() {
            for i in &mut variant.field_offsets {
                if *i <= old_ity_size {
                    assert_eq!(*i, old_ity_size);
                    *i = new_ity_size;
                }
            }
            // We might be making the struct larger.
            if variants_info[variant_idx].size <= old_ity_size {
                variants_info[variant_idx].size = new_ity_size;
            }
        }
    }

    let tag_valid_range = {
        let tag_size = ity.size();
        let tags = necessary_discriminants.into_iter().map(|d| tag_size.truncate(d));
        WrappingRange::smallest_range_containing(tags, tag_size)
            // We might have no inhabited variants, so pretend there's at least one.
            .unwrap_or(WrappingRange { start: 0, end: 0 })
    };

    // for an enum that does NOT have an explicit repr, and only has discriminants 0..=1, use Bool for it
    if repr.int.is_none()
        && !repr.c()
        && matches!(tag_valid_range, WrappingRange { start: 0, end: 1 })
        && ity == Integer::I8
    {
        Scalar::Initialized { value: Primitive::Bool, valid_range: tag_valid_range }
    } else {
        Scalar::Initialized { value: Primitive::Int(ity, signedness), valid_range: tag_valid_range }
    }
}

fn variant_is_inhabited<'a, VariantIdx, FieldIdx, F>(variant: &IndexSlice<FieldIdx, F>) -> bool
where
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    variant.iter().all(|f| !f.is_uninhabited())
}

fn calculate_tagged_layout<'a, Cx: HasDataLayout, FieldIdx, VariantIdx, F>(
    calculator: &LayoutCalculator<Cx>,
    repr: &ReprOptions,
    variants: &IndexSlice<VariantIdx, IndexVec<FieldIdx, F>>,
    discr_range_of_repr: impl Fn(RangeFrom<i128>, RangeToInclusive<u128>) -> (Integer, Signedness),
    discriminants: impl Iterator<Item = (VariantIdx, u128)>,
) -> LayoutCalculatorResult<FieldIdx, VariantIdx, F>
where
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    let dl = calculator.cx.data_layout();
    let discr_size = Integer::from_attr(dl, repr.discr_type()).size();

    let necessary_discriminants: Vec<u128> = discriminants
        .filter(|&(i, _)| repr.c() || variant_is_inhabited(&variants[i]))
        .map(|(_, val)| val)
        .collect();

    let (min_ity, signedness) =
        calculate_tagged_min_ity(repr, &necessary_discriminants, discr_size, discr_range_of_repr);

    let mut align = Align::ONE;
    let mut max_repr_align = repr.align;
    let mut unadjusted_abi_align = align;
    let mut combined_seed = repr.field_shuffle_seed;

    let mut size = Size::ZERO;

    // We're interested in the smallest alignment, so start large.
    let mut start_align = Align::from_bytes(256).unwrap();
    assert_eq!(Integer::for_align(dl, start_align), None);

    // repr(C) on an enum tells us to make a (tag, union) layout,
    // so we need to grow the prefix alignment to be at least
    // the alignment of the union. (This value is used both for
    // determining the alignment of the overall enum, and the
    // determining the alignment of the payload after the tag.)
    let prefix_align = if repr.c() {
        variants
            .iter()
            .flatten()
            .fold(min_ity.align(dl), |prefix_align, field| prefix_align.max(field.align))
    } else {
        min_ity.align(dl)
    };

    let mut variants_info = IndexVec::<VariantIdx, _>::with_capacity(variants.len());

    // Create the set of structs that represent each variant.
    let mut layout_variants = variants
        .iter()
        .map(|field_layouts| {
            let st = calculator.layout_of_univariant(
                field_layouts,
                repr,
                StructKind::Prefixed(min_ity.size(), prefix_align),
                ExposeNiches::Enabled, // no enum is like UnsafeCell/UnsafePinned
            )?;

            variants_info.push(VariantLayoutInfo {
                align_abi: st.align,
                backend_repr: st.backend_repr,
                size: st.size,
            });

            // Find the first field we can't move later
            // to make room for a larger discriminant.
            for field_idx in st.fields.index_by_increasing_offset() {
                let field = &field_layouts[FieldIdx::new(field_idx)];
                if !field.is_1zst() {
                    start_align = start_align.min(field.align);
                    break;
                }
            }
            size = cmp::max(size, st.size);
            align = align.max(st.align);
            max_repr_align = max_repr_align.max(st.max_repr_align);
            unadjusted_abi_align = unadjusted_abi_align.max(st.unadjusted_abi_align);
            combined_seed = combined_seed.wrapping_add(st.randomization_seed);
            Ok(VariantLayout::from_layout(st))
        })
        .collect::<Result<IndexVec<VariantIdx, _>, _>>()?;

    // Align the maximum variant size to the largest alignment.
    let size = size.align_to(align);

    // FIXME(oli-obk): deduplicate and harden these checks
    if size.bytes() >= dl.obj_size_bound() {
        return Err(LayoutCalculatorError::SizeOverflow);
    }

    let tag = finalize_tag_and_patch_variants(
        dl,
        repr,
        min_ity,
        start_align,
        signedness,
        necessary_discriminants,
        &mut layout_variants,
        &mut variants_info,
    );
    let abi = calculate_tagged_abi(calculator, &layout_variants, variants, size, align, tag);

    // If we pick a "clever" (by-value) ABI, we might have to adjust the ABI of the
    // variants to ensure they are consistent. This is because a downcast is
    // semantically a NOP, and thus should not affect layout.
    if matches!(abi, BackendRepr::Scalar(..) | BackendRepr::ScalarPair { .. }) {
        for (i, variant) in layout_variants.iter_enumerated_mut() {
            let info = &mut variants_info[i];
            // We only do this for variants with fields; the others are not accessed anyway.
            // Also do not overwrite any already existing "clever" ABIs.
            if matches!(info.backend_repr, BackendRepr::Memory { .. } if variant.has_fields()) {
                // Also need to bump up the size, so that the entire value fits in here.
                info.size = cmp::max(info.size, size);
            }
        }
    }

    let largest_niche = Niche::from_scalar(dl, Size::ZERO, tag);

    Ok(LayoutData {
        uninhabited: layout_variants.iter().all(|v| v.is_uninhabited()),
        variants: Variants::Multiple {
            tag,
            tag_encoding: TagEncoding::Direct,
            tag_field: FieldIdx::new(0),
            variants: layout_variants,
        },
        fields: FieldsShape::Arbitrary {
            offsets: [Size::ZERO].into(),
            in_memory_order: [FieldIdx::new(0)].into(),
        },
        largest_niche,
        backend_repr: abi,
        align,
        size,
        max_repr_align,
        unadjusted_abi_align,
        trivial_abi: size == Size::ZERO && align == Align::ONE && !repr.c(),
        randomization_seed: combined_seed,
    })
}

struct VariantLayoutInfo {
    align_abi: Align,
    backend_repr: BackendRepr,
    size: Size,
}

/// We are trying to add the tag at `niche_offset` with `niche_size` size in variants
/// that are not `largest_variant_index`. The layout in these variants must be changed
/// such that the data stored does not overlap with the tag.
fn try_fit_variants_around_niche_tag<VariantIdx: Idx, FieldIdx: Idx>(
    mut variant_layouts: IndexVec<VariantIdx, VariantLayout<FieldIdx>>,
    variants_info: &mut IndexSlice<VariantIdx, VariantLayoutInfo>,
    largest_variant_index: VariantIdx,
    niche_offset: Size,
    niche_size: Size,
    size: Size,
) -> Option<IndexVec<VariantIdx, VariantLayout<FieldIdx>>> {
    for (i, layout) in variant_layouts.iter_enumerated_mut() {
        if i == largest_variant_index {
            continue;
        }

        layout.largest_niche = None;

        let info = &mut variants_info[i];

        if info.size <= niche_offset {
            // This variant will fit before the niche.
            continue;
        }

        // Determine if it'll fit after the niche.
        let this_align = info.align_abi;
        let this_offset = (niche_offset + niche_size).align_to(this_align);

        if this_offset + info.size > size {
            return None;
        }

        // It'll fit, but we need to make some adjustments.
        for offset in layout.field_offsets.iter_mut() {
            *offset += this_offset;
        }

        // It can't be a Scalar or ScalarPair because the offset isn't 0.
        if !layout.is_uninhabited() {
            info.backend_repr = BackendRepr::Memory { sized: true };
        }
        info.size += this_offset;
    }
    Some(variant_layouts)
}

fn calculate_niche_abi<VariantIdx: Idx>(
    variants_info: &IndexSlice<VariantIdx, VariantLayoutInfo>,
    niche_scalar: Scalar,
    largest_variant_index: VariantIdx,
    size: Size,
    align: Align,
    niche_offset: Size,
) -> BackendRepr {
    let others_zst = variants_info
        .iter_enumerated()
        .all(|(i, info)| i == largest_variant_index || info.size == Size::ZERO);
    let same_size = size == variants_info[largest_variant_index].size;
    let same_align = align == variants_info[largest_variant_index].align_abi;

    if same_size && same_align && others_zst {
        match variants_info[largest_variant_index].backend_repr {
            // When the total alignment and size match, we can use the
            // same ABI as the scalar variant with the reserved niche.
            BackendRepr::Scalar(_) => BackendRepr::Scalar(niche_scalar),
            BackendRepr::ScalarPair { a: first, b: second, b_offset } => {
                // Only the niche is guaranteed to be initialised,
                // so use union layouts for the other primitive.
                if niche_offset == Size::ZERO {
                    BackendRepr::ScalarPair { a: niche_scalar, b: second.to_union(), b_offset }
                } else {
                    BackendRepr::ScalarPair { a: first.to_union(), b: niche_scalar, b_offset }
                }
            }
            _ => BackendRepr::Memory { sized: true },
        }
    } else {
        BackendRepr::Memory { sized: true }
    }
}

fn calculate_niche_filling_layout<'a, Cx: HasDataLayout, FieldIdx, VariantIdx, F>(
    calculator: &LayoutCalculator<Cx>,
    repr: &ReprOptions,
    variants: &IndexSlice<VariantIdx, IndexVec<FieldIdx, F>>,
) -> Option<LayoutData<FieldIdx, VariantIdx>>
where
    FieldIdx: Idx,
    VariantIdx: Idx,
    F: Deref<Target = &'a LayoutData<FieldIdx, VariantIdx>> + fmt::Debug + Copy,
{
    let dl = calculator.cx.data_layout();
    if repr.inhibit_enum_layout_opt() {
        return None;
    }

    if variants.len() < 2 {
        return None;
    }

    let mut align = Align::ONE;
    let mut max_repr_align = repr.align;
    let mut unadjusted_abi_align = align;
    let mut combined_seed = repr.field_shuffle_seed;

    let mut variants_info = IndexVec::<VariantIdx, _>::with_capacity(variants.len());
    let variant_layouts = variants
        .iter()
        .map(|v| {
            let st = calculator
                .layout_of_univariant(
                    v,
                    repr,
                    StructKind::AlwaysSized,
                    ExposeNiches::Enabled, // no enum is like UnsafeCell/UnsafePinned
                )
                .ok()?;

            variants_info.push(VariantLayoutInfo {
                align_abi: st.align,
                backend_repr: st.backend_repr,
                size: st.size,
            });

            align = align.max(st.align);
            max_repr_align = max_repr_align.max(st.max_repr_align);
            unadjusted_abi_align = unadjusted_abi_align.max(st.unadjusted_abi_align);
            combined_seed = combined_seed.wrapping_add(st.randomization_seed);

            Some(VariantLayout::from_layout(st))
        })
        .collect::<Option<IndexVec<VariantIdx, _>>>()?;

    let largest_variant_index = variant_layouts
        .iter_enumerated()
        .max_by_key(|&(i, _layout)| variants_info[i].size.bytes())
        .map(|(i, _layout)| i)?;

    let needs_disc =
        |index: VariantIdx| index != largest_variant_index && !absent(&variants[index]);
    let niche_variants = RangeInclusive {
        start: variants.indices().find(|v| needs_disc(*v)).unwrap(),
        last: variants.indices().rev().find(|v| needs_disc(*v)).unwrap(),
    };

    let count = (niche_variants.last.index() as u128 - niche_variants.start.index() as u128) + 1;

    // Use the largest niche in the largest variant.
    let niche = variant_layouts[largest_variant_index].largest_niche?;
    let (niche_start, niche_scalar) = niche.reserve(dl, count)?;
    let size = variants_info[largest_variant_index].size.align_to(align);

    let variant_layouts = try_fit_variants_around_niche_tag(
        variant_layouts,
        &mut variants_info,
        largest_variant_index,
        niche.offset,
        niche.value.size(dl),
        size,
    )?;

    let abi = calculate_niche_abi(
        &variants_info,
        niche_scalar,
        largest_variant_index,
        size,
        align,
        niche.offset,
    );

    let layout = LayoutData {
        uninhabited: variant_layouts.iter().all(|v| v.is_uninhabited()),
        variants: Variants::Multiple {
            tag: niche_scalar,
            tag_encoding: TagEncoding::Niche {
                untagged_variant: largest_variant_index,
                niche_variants,
                niche_start,
            },
            tag_field: FieldIdx::new(0),
            variants: variant_layouts,
        },
        fields: FieldsShape::Arbitrary {
            offsets: [niche.offset].into(),
            in_memory_order: [FieldIdx::new(0)].into(),
        },
        backend_repr: abi,
        largest_niche: Niche::from_scalar(dl, niche.offset, niche_scalar),
        size,
        align,
        max_repr_align,
        unadjusted_abi_align,
        trivial_abi: size == Size::ZERO && align == Align::ONE && !repr.c(),
        randomization_seed: combined_seed,
    };

    Some(layout)
}
