use super::{Heterogeneous, HomogeneousAggregate, Reg, RegKind};
use crate::{
    Align, BackendLaneCount, FieldsShape, NumScalableVectors, Primitive, Size, TyAbiInterface,
    TyAndLayout, Variants,
};

/// The layout information used to classify function arguments and return values
/// according to a calling convention.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbiShape {
    /// Zero-sized. Never trivial as an argument (trivial ZSTs are skipped);
    /// as a field, its alignment can affect the containing struct.
    Zst {
        align: Align,
    },
    Scalar {
        primitive: Primitive,
        size: Size,
        align: Align,
    },
    /// A complex number: a real then an imaginary part, both of type `element`.
    /// A separate variant because C ABIs give `_Complex` its own passing rules.
    Complex {
        element: Primitive,
        size: Size,
        align: Align,
    },
    Vector {
        element: Primitive,
        len: BackendLaneCount,
        size: Size,
        align: Align,
    },
    ScalableVector {
        element: Primitive,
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
    Primitive,
    Record {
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
pub enum AbiLeaf {
    Scalar(Primitive),
    Vector(Primitive),
    ScalableVector,
}

impl AbiShape {
    pub fn new<'a, Ty: TyAbiInterface<'a, C> + Copy, C>(
        cx: &C,
        layout: TyAndLayout<'a, Ty>,
    ) -> Self {
        if let Some(shape) = layout.non_aggregate_shape(cx) {
            return shape;
        }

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
                        Some(Self::Scalar { primitive, .. }) => Some(AbiLeaf::Scalar(primitive)),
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

    pub fn homogeneous_aggregate(&self) -> Result<HomogeneousAggregate, Heterogeneous> {
        use HomogeneousAggregate::{Homogeneous, NoData};

        match *self {
            Self::Zst { .. } => Ok(NoData),
            Self::Scalar { primitive, size, .. } => {
                Ok(Homogeneous(Reg { kind: RegKind::from_primitive(primitive), size }))
            }
            Self::Vector { element, size, .. } => {
                Ok(Homogeneous(Reg { kind: RegKind::Vector { hint_vector_elem: element }, size }))
            }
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
    pub fn scalar_primitive(&self) -> Option<Primitive> {
        match self {
            Self::Scalar { primitive, .. } => Some(*primitive),
            Self::Aggregate { size, fields: AbiFields::Record { fields, .. }, .. } => fields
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
            Self::Scalar { primitive, .. } | Self::Complex { element: primitive, .. } => {
                matches!(primitive, Primitive::Float(_))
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
            Self::Zst { .. } => Some(Size::ZERO),
            Self::Scalar { size, .. }
            | Self::Complex { size, .. }
            | Self::Vector { size, .. }
            | Self::Aggregate { size, .. } => Some(size),
            Self::Opaque { size, .. } => size,
            // ScalableVectors are not handled by this code
            Self::ScalableVector { .. } => None,
        }
    }

    fn is_1zst(&self) -> bool {
        matches!(self, Self::Zst { align } if *align == Align::ONE)
    }
}

impl AbiFields {
    fn contains_float_scalar(&self) -> bool {
        match self {
            Self::Primitive => false,
            Self::Record { fields, .. } => {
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
            FieldsShape::Primitive => Self::Primitive,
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
                Self::Record { fields, memory_order }
            }
        }
    }

    fn homogeneous(&self, start: Size) -> Result<(HomogeneousAggregate, Size), Heterogeneous> {
        use HomogeneousAggregate::NoData;

        let mut unit = NoData;
        let mut extent = start;
        match self {
            Self::Primitive => unreachable!("aggregates cannot have primitive fields"),
            Self::Record { fields, .. } => {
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
