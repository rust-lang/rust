use rustc_span::bug;

use super::{Heterogeneous, HomogeneousAggregate, Reg, RegKind};
use crate::{
    AddressSpace, Align, BackendLaneCount, FieldsShape, Float, Integer, NumScalableVectors,
    Primitive, Signedness, Size, TagEncoding, TyAbiInterface, TyAndLayout, Variants,
};

/// The layout information used to classify function arguments and return values
/// according to a calling convention.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbiShape {
    Scalar(AbiPrimitive),
    /// A complex number: a real then an imaginary part, both of type `element`.
    /// A separate variant because C ABIs give `_Complex` its own passing rules.
    Complex(AbiPrimitive),
    Vector {
        element: AbiPrimitive,
        len: BackendLaneCount,
        size: Size,
        align: Align,
    },
    ScalableVector {
        element: AbiPrimitive,
        min_len: BackendLaneCount,
        number_of_vectors: NumScalableVectors,
        min_size: Size,
        align: Align,
    },
    Aggregate {
        size: Size,
        align: Align,
        unadjusted_align: Align,
        fields: AbiFields,
    },
    Opaque {
        size: Option<Size>,
        align: Align,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbiFields {
    Struct {
        // TODO: (Jamesbarford) - Store the fields in memory order. This does
        // however change the ABI if we do so.
        fields: Box<[AbiField]>,
        /// Field indices in memory order, if it differs from declaration.
        memory_order: Option<Box<[usize]>>,
    },
    Union {
        members: Box<[AbiShape]>,
        transparent_member: Option<usize>,
    },
    Array {
        element: Box<AbiShape>,
        stride: Size,
        len: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbiField {
    pub offset: Size,
    pub shape: AbiShape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiFloat {
    F16,
    F16B,
    F32,
    F64,
    X87F80,
    F128,
    PpcF128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiPrimitive {
    Bool,
    Int(bool, Size, Align),
    Float(AbiFloat, Size, Align),
    Pointer(AddressSpace, Size, Align),
}

impl AbiPrimitive {
    fn size(self) -> Size {
        match self {
            AbiPrimitive::Bool => Size::from_bytes(1),
            AbiPrimitive::Int(_, size, _)
            | AbiPrimitive::Float(_, size, _)
            | AbiPrimitive::Pointer(_, size, _) => size,
        }
    }

    fn align(self) -> Align {
        match self {
            AbiPrimitive::Bool => Align::ONE,
            AbiPrimitive::Int(_, _, align)
            | AbiPrimitive::Float(_, _, align)
            | AbiPrimitive::Pointer(_, _, align) => align,
        }
    }

    // TODO: Remove this
    fn to_primitive(self) -> Primitive {
        match self {
            AbiPrimitive::Bool => Primitive::Bool,
            AbiPrimitive::Int(signed, size, _) => {
                let signedness = if signed { Signedness::Signed } else { Signedness::Unsigned };
                match size.bits() {
                    8 => Primitive::Int(Integer::I8, signedness),
                    16 => Primitive::Int(Integer::I16, signedness),
                    32 => Primitive::Int(Integer::I32, signedness),
                    64 => Primitive::Int(Integer::I64, signedness),
                    128 => Primitive::Int(Integer::I128, signedness),
                    _ => bug!("Invalid integer bit size: {}", size.bits()),
                }
            }
            AbiPrimitive::Float(abi_float, _, _) => match abi_float {
                AbiFloat::F16 => Primitive::Float(Float::F16),
                AbiFloat::F16B => Primitive::Float(Float::F16B),
                AbiFloat::F32 => Primitive::Float(Float::F32),
                AbiFloat::F64 => Primitive::Float(Float::F64),
                AbiFloat::X87F80 => Primitive::Float(Float::X87F80),
                AbiFloat::F128 => Primitive::Float(Float::F128),
                AbiFloat::PpcF128 => Primitive::Float(Float::PpcF128),
            },
            AbiPrimitive::Pointer(address_space, _, _) => Primitive::Pointer(address_space),
        }
    }
}

impl AbiShape {
    pub fn new<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
        cx: &C,
        layout: TyAndLayout<'a, Ty>,
    ) -> Self {
        if let Some(shape) = layout.non_aggregate_shape(cx) {
            shape
        } else if matches!(layout.variants, Variants::Empty) {
            Self::create_zst(layout)
        } else {
            Self::create_aggregate(cx, layout)
        }
    }

    fn create_aggregate<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
        cx: &C,
        layout: TyAndLayout<'a, Ty>,
    ) -> Self {
        let size = layout.size;
        let align = layout.align;
        let transparent_field =
            if layout.is_transparent() { layout.non_1zst_field(cx) } else { None };

        if let Some((index, field)) = transparent_field
            && layout.fields.offset(index.as_usize()) == Size::ZERO
            && size == field.size
            && layout.align == field.align
            && layout.unadjusted_abi_align == field.unadjusted_abi_align
        {
            return Self::new(cx, field);
        }

        if matches!(layout.variants, Variants::Multiple { .. }) {
            return Self::lower_variants(cx, layout);
        }
        let fields =
            AbiFields::new(cx, layout, transparent_field.map(|(index, _)| index.as_usize()));

        Self::Aggregate { size, align, unadjusted_align: layout.unadjusted_abi_align, fields }
    }

    fn lower_variants<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
        cx: &C,
        layout: TyAndLayout<'a, Ty>,
    ) -> Self {
        let Variants::Multiple { tag_encoding, tag_field, variants, .. } = &layout.variants else {
            unreachable!();
        };
        let tag_index = tag_field.as_usize();
        let tag_layout = layout.field(cx, tag_index);
        let tag =
            AbiField { offset: layout.fields.offset(tag_index), shape: Self::new(cx, tag_layout) };
        let tag_size = tag_layout.size;
        if tag.offset == Size::ZERO && tag_size == layout.size && tag_layout.align == layout.align {
            return tag.shape;
        }

        let is_enum = layout.is_enum();
        let payload: Option<(Size, Size, Align)> = Ty::is_repr_c_enum(layout).then(|| {
            // Uninhabited variants also contribute to the payload union's layout.
            let mut align = Align::ONE;
            let mut end = Size::ZERO;
            for index in variants.indices() {
                let variant = layout.for_variant(cx, index);
                for i in 0..variant.fields.count() {
                    let field = variant.field(cx, i);
                    align = align.max(field.align);
                    end = end.max(variant.fields.offset(i) + field.size);
                }
            }
            let offset = tag_size.align_to(align.max(tag_layout.align));
            let size = (end.max(offset) - offset).align_to(align);
            (offset, size, align)
        });
        let mut members = Vec::new();
        if !is_enum {
            // Coroutines also have variant layouts. Their shared fields can overlap fields
            // in the state layouts, so include the shared prefix as another union member.
            members.push(Self::Aggregate {
                size: layout.size,
                align: layout.align,
                unadjusted_align: layout.unadjusted_abi_align,
                fields: AbiFields::new(cx, layout, None),
            });
        }
        for (index, variant) in variants.iter_enumerated() {
            if variant.is_uninhabited() {
                continue;
            }
            let variant = layout.for_variant(cx, index);
            let mut fields = Vec::new();
            let mut size = Size::ZERO;
            let mut align = Align::ONE;
            if payload.is_none()
                && is_enum
                && !matches!(tag_encoding, TagEncoding::Niche { untagged_variant, .. } if *untagged_variant == index)
            {
                // With a primitive representation, each member starts with the tag.
                // In a niche encoding, the untagged variant stores the niche in its own fields.
                fields.push(tag.clone());
                size = tag.offset + tag_size;
                align = tag_layout.align;
            }

            // A C enum stores the tag and payload union as separate struct fields.
            let base = payload.map_or(Size::ZERO, |(offset, ..)| offset);
            for i in 0..variant.fields.count() {
                let field = variant.field(cx, i);
                let offset = variant.fields.offset(i) - base;
                size = size.max(offset + field.size);
                align = align.max(field.align);
                fields.push(AbiField { offset, shape: Self::new(cx, field) });
            }
            members.push(Self::Aggregate {
                size: size.align_to(align),
                align,
                unadjusted_align: align,
                fields: AbiFields::structure(fields.into_boxed_slice()),
            });
        }

        let union =
            AbiFields::Union { members: members.into_boxed_slice(), transparent_member: None };
        let fields = if let Some((offset, size, align)) = payload {
            AbiFields::structure(Box::new([
                tag,
                AbiField {
                    offset,
                    shape: Self::Aggregate { size, align, unadjusted_align: align, fields: union },
                },
            ]))
        } else {
            union
        };
        Self::Aggregate {
            size: layout.size,
            align: layout.align,
            unadjusted_align: layout.unadjusted_abi_align,
            fields,
        }
    }

    fn create_zst<'a, Ty>(layout: TyAndLayout<'a, Ty>) -> Self {
        debug_assert!(layout.size == Size::ZERO);
        Self::Aggregate {
            size: layout.size,
            align: layout.align,
            unadjusted_align: layout.unadjusted_abi_align,
            fields: AbiFields::Struct { fields: Box::default(), memory_order: None },
        }
    }

    pub fn homogeneous_aggregate(&self) -> Result<HomogeneousAggregate, Heterogeneous> {
        use HomogeneousAggregate::Homogeneous;

        match *self {
            Self::Scalar(primitive) => Ok(Homogeneous(Reg {
                kind: RegKind::from_primitive(primitive.to_primitive()),
                size: primitive.size(),
            })),
            Self::Vector { element, size, .. } => Ok(Homogeneous(Reg {
                // (Jamesbarford) TODO: Change `RegKind.Vector` to use an
                // `AbiPrimitive` ?
                kind: RegKind::Vector { hint_vector_elem: element.to_primitive() },
                size,
            })),
            Self::ScalableVector { .. } => {
                unreachable!("homogeneous aggregates cannot contain scalable vectors");
            }
            Self::Aggregate { size, ref fields, .. } => {
                let (unit, extent) = fields.homogeneous()?;
                if extent != size {
                    return Err(Heterogeneous);
                }
                Ok(unit)
            }
            Self::Complex { .. } | Self::Opaque { .. } => Err(Heterogeneous),
        }
    }

    /// Finds the scalar that occupies the whole shape, including through wrappers.
    pub fn scalar_primitive(&self) -> Option<AbiPrimitive> {
        match self {
            Self::Scalar(primitive) => Some(*primitive),
            Self::Aggregate { size, fields: AbiFields::Struct { fields, .. }, .. } => fields
                .iter()
                .find(|field| {
                    field.offset == Size::ZERO && field.shape.fixed_size() == Some(*size)
                })?
                .shape
                .scalar_primitive(),
            Self::Aggregate { size, fields: AbiFields::Union { members, .. }, .. } => {
                let mut members =
                    members.iter().filter(|member| member.fixed_size() != Some(Size::ZERO));
                let first = members.next()?;
                let primitive = first.scalar_primitive()?;
                (first.fixed_size() == Some(*size)
                    && members.all(|member| {
                        member.fixed_size() == Some(*size)
                            && member.scalar_primitive() == Some(primitive)
                    }))
                .then_some(primitive)
            }
            _ => None,
        }
    }

    pub fn contains_float_scalar(&self) -> bool {
        match self {
            Self::Scalar(primitive) | Self::Complex(primitive) => {
                matches!(primitive, AbiPrimitive::Float(_, _, _))
            }
            Self::Aggregate { fields, .. } => fields.contains_float_scalar(),
            _ => false,
        }
    }

    /// Returns the fixed size in bytes if known.
    pub fn fixed_size(&self) -> Option<Size> {
        match *self {
            Self::Complex(primitive) | Self::Scalar(primitive) => Some(primitive.size()),
            Self::Vector { size, .. } | Self::Aggregate { size, .. } => Some(size),
            Self::Opaque { size, .. } => size,
            // ScalableVectors are not handled by this code as min_size is
            // not the size
            Self::ScalableVector { .. } => None,
        }
    }

    /// Returns the alignment in bytes if known.
    pub fn align(&self) -> Align {
        match *self {
            Self::Complex(primitive) | Self::Scalar(primitive) => primitive.align(),
            Self::Aggregate { align, .. }
            | Self::Vector { align, .. }
            | Self::Opaque { align, .. }
            | Self::ScalableVector { align, .. } => align,
        }
    }

    fn is_1zst(&self) -> bool {
        self.fixed_size() == Some(Size::ZERO) && self.align() == Align::ONE
    }
}

impl AbiFields {
    fn contains_float_scalar(&self) -> bool {
        match self {
            Self::Struct { fields, .. } => {
                fields.iter().any(|field| field.shape.contains_float_scalar())
            }
            Self::Union { members, .. } => members.iter().any(AbiShape::contains_float_scalar),
            Self::Array { element, len, .. } => *len != 0 && element.contains_float_scalar(),
        }
    }

    fn new<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
        cx: &C,
        layout: TyAndLayout<'a, Ty>,
        transparent_member: Option<usize>,
    ) -> Self {
        match layout.fields {
            // Scalars and empty layouts are handled by `AbiShape::new`.
            FieldsShape::Primitive => unreachable!(),
            FieldsShape::Union(count) => Self::Union {
                members: (0..count.get()).map(|i| AbiShape::new(cx, layout.field(cx, i))).collect(),
                transparent_member,
            },
            FieldsShape::Array { stride, count } => Self::Array {
                element: Box::new(AbiShape::new(cx, layout.field(cx, 0))),
                stride,
                len: count,
            },
            FieldsShape::Arbitrary { .. } => {
                let fields = (0..layout.fields.count())
                    .map(|i| AbiField {
                        offset: layout.fields.offset(i),
                        shape: AbiShape::new(cx, layout.field(cx, i)),
                    })
                    .collect();
                let memory_order = layout
                    .fields
                    .index_by_increasing_offset()
                    .enumerate()
                    .any(|(i, index)| i != index)
                    .then(|| layout.fields.index_by_increasing_offset().collect());
                Self::Struct { fields, memory_order }
            }
        }
    }

    fn structure(fields: Box<[AbiField]>) -> Self {
        let offsets_in_order = fields.windows(2).all(|pair| pair[0].offset <= pair[1].offset);
        let memory_order = (!offsets_in_order).then(|| {
            let mut indices: Box<[_]> = (0..fields.len()).collect();
            indices.sort_by_key(|&i| fields[i].offset);
            indices
        });
        Self::Struct { fields, memory_order }
    }

    fn homogeneous(&self) -> Result<(HomogeneousAggregate, Size), Heterogeneous> {
        use HomogeneousAggregate::NoData;

        let mut unit = NoData;
        let mut extent = Size::ZERO;
        match self {
            Self::Struct { fields, .. } => {
                for field in fields {
                    if field.shape.is_1zst() {
                        continue;
                    }
                    if field.offset != extent {
                        return Err(Heterogeneous);
                    }
                    unit = unit.merge(field.shape.homogeneous_aggregate()?)?;
                    extent += field.shape.fixed_size().ok_or(Heterogeneous)?;
                }
            }
            Self::Union { members, .. } => {
                for member in members {
                    if member.is_1zst() {
                        continue;
                    }
                    unit = unit.merge(member.homogeneous_aggregate()?)?;
                    extent = extent.max(member.fixed_size().ok_or(Heterogeneous)?);
                }
            }
            Self::Array { element, stride, len } => {
                if *len != 0 {
                    unit = element.homogeneous_aggregate()?;
                }
                extent = *stride * *len;
            }
        }
        Ok((unit, extent))
    }
}
