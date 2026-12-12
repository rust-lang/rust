use rustc_span::bug;

use super::{Heterogeneous, HomogeneousAggregate, Reg, RegKind};
use crate::{
    AddressSpace, Align, BackendLaneCount, FieldsShape, Float, Integer, NumScalableVectors,
    Primitive, Signedness, Size, TyAbiInterface, TyAndLayout, Variants,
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
        variants: Box<[AbiVariant]>,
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbiVariant {
    pub size: Size,
    pub align: Align,
    pub uninhabited: bool,
    /// The offsets are relative to the enclosing enum, including its prefix.
    pub fields: AbiFields,
    pub leaf: Option<AbiLeaf>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiLeaf {
    Scalar(AbiPrimitive),
    Vector(AbiPrimitive),
    ScalableVector,
}

impl AbiShape {
    pub fn new<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
        cx: &C,
        layout: TyAndLayout<'a, Ty>,
    ) -> Self {
        if let Some(shape) = layout.non_aggregate_shape(cx) {
            return shape;
        } else if let Some(never_shape) = layout.never_ty_shape() {
            // We cannot access `TyKind` and it is the enum that denotes `Never`
            never_shape
        } else {
            Self::create_aggreate(cx, layout)
        }
    }

    fn create_aggreate<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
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

        let variants = match &layout.variants {
            Variants::Multiple { variants, .. } => variants
                .indices()
                .map(|index| {
                    let variant = layout.for_variant(cx, index);
                    let leaf = match variant.non_aggregate_shape(cx) {
                        Some(Self::Scalar(primitive)) => Some(AbiLeaf::Scalar(primitive)),
                        Some(Self::Vector { element, .. }) => Some(AbiLeaf::Vector(element)),
                        Some(Self::ScalableVector { .. }) => Some(AbiLeaf::ScalableVector),
                        _ => None,
                    };
                    AbiVariant {
                        size: variant.size,
                        align: variant.align,
                        uninhabited: variant.is_uninhabited(),
                        fields: AbiFields::new(cx, variant, None),
                        leaf,
                    }
                })
                .collect(),
            Variants::Single { .. } | Variants::Empty => Box::default(),
        };

        Self::Aggregate {
            size,
            align,
            unadjusted_align: layout.unadjusted_abi_align,
            fields: AbiFields::new(
                cx,
                layout,
                transparent_field.map(|(index, _)| index.as_usize()),
            ),
            variants,
        }
    }

    pub fn create_zst<'a, Ty>(layout: TyAndLayout<'a, Ty>) -> Self {
        debug_assert!(layout.size == Size::ZERO);
        Self::Aggregate {
            size: layout.size,
            align: layout.align,
            unadjusted_align: layout.unadjusted_abi_align,
            fields: AbiFields::Struct { fields: Box::default(), memory_order: None },
            variants: Box::default(),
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
                // `AbiPrimitive`
                kind: RegKind::Vector { hint_vector_elem: element.to_primitive() },
                size,
            })),
            Self::ScalableVector { .. } => {
                unreachable!("homogeneous aggregates cannot contain scalable vectors");
            }
            Self::Aggregate { size, ref fields, ref variants, .. } => {
                let (mut unit, mut extent) = fields.homogeneous(Size::ZERO)?;
                // Each variant starts after the shared prefix, including the discriminant.
                let prefix_end = extent;
                for variant in variants {
                    let (variant_unit, variant_extent) = variant.fields.homogeneous(prefix_end)?;
                    unit = unit.merge(variant_unit)?;
                    extent = extent.max(variant_extent);
                }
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
            Self::Aggregate { fields, variants, .. } => {
                fields.contains_float_scalar()
                    || variants.iter().any(|variant| {
                        !variant.uninhabited && variant.fields.contains_float_scalar()
                    })
            }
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
            // We've handled Scalar primitives and the never type elsewhere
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

    fn homogeneous(&self, start: Size) -> Result<(HomogeneousAggregate, Size), Heterogeneous> {
        use HomogeneousAggregate::NoData;

        let mut unit = NoData;
        let mut extent = start;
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
                assert_eq!(start, Size::ZERO);
                if *len != 0 {
                    unit = element.homogeneous_aggregate()?;
                }
                extent = *stride * *len;
            }
        }
        Ok((unit, extent))
    }
}
