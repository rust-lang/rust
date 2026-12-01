use arrayvec::ArrayVec;
use rustc_abi::{
    BackendRepr, CanonAbi, FieldsShape, Float, HasDataLayout, Integer, Numeric, Primitive, Reg,
    RegKind, Signedness, Size, TyAbiInterface, TyAndLayout,
};

use crate::callconv::{
    ArgAbi, ArgAttribute, ArgExtension, CastTarget, ComputeCallConv, PassMode, Uniform,
};

enum NonTrivialPair<'a, Ty> {
    Single(TyAndLayout<'a, Ty>),
    OffsetPair(TyAndLayout<'a, Ty>, Size, TyAndLayout<'a, Ty>),
}

fn extend_integer_width_mips<Ty>(arg: &mut ArgAbi<'_, Ty>, bits: u64) {
    // Always sign extend u32 values on 64-bit mips
    if let BackendRepr::Scalar(scalar) = arg.layout.backend_repr
        && let Primitive::Int(Integer::I32, Signedness::Unsigned) = scalar.primitive()
        && let PassMode::Direct(ref mut attrs) = arg.mode
    {
        attrs.ext(ArgExtension { signedness: Signedness::Signed, with_assumption: true });
        return;
    }

    arg.extend_integer_width_to(bits);
}

// Return types only: finds and makes sure there are at most two non-trivial-ABI fields, sorted by
// increasing offset.
fn non_trivial_pair<'a, Ty, C>(
    cx: &C,
    layout: TyAndLayout<'a, Ty>,
) -> Option<NonTrivialPair<'a, Ty>>
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    let mut found = None;
    for field_idx in layout.fields.index_by_increasing_offset() {
        let field = layout.field(cx, field_idx);
        if field.has_trivial_abi() {
            continue;
        }
        match found {
            None => {
                assert_eq!(layout.fields.offset(field_idx), Size::ZERO);
                found = Some(NonTrivialPair::Single(field));
            }
            Some(NonTrivialPair::Single(arg0)) => {
                let offset = layout.fields.offset(field_idx);
                found = Some(NonTrivialPair::OffsetPair(arg0, offset, field));
            }
            Some(NonTrivialPair::OffsetPair(..)) => {
                found = None;
                break;
            }
        }
    }
    found
}

fn float_reg<'a, Ty, C>(field: TyAndLayout<'a, Ty>) -> Option<Reg>
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    match field.backend_repr {
        BackendRepr::Scalar(scalar) => match scalar.primitive() {
            Primitive::Float(float) => {
                match float {
                    // C does not have the f16 type
                    Float::F16 => None,
                    Float::F32 => Some(Reg::f32()),
                    Float::F64 => Some(Reg::f64()),
                    Float::F128 => Some(Reg::f128()),
                    Float::F16B => unreachable!("`f16b` unsupported on mips64"),
                    Float::X87F80 => unreachable!("`x87_f80` unsupported on mips64"),
                    Float::PpcF128 => unreachable!("`ppcf128` unsupported on mips64"),
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn classify_ret<'a, Ty, C>(cx: &C, ret: &mut ArgAbi<'a, Ty>, offset: &mut Size)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    if !ret.layout.is_aggregate() {
        extend_integer_width_mips(ret, 64);
        return;
    }

    let size = ret.layout.size;
    let bits = size.bits();
    if bits <= 128 {
        // NOTE: Complex<f128> is returned indirectly.
        if let Some(component) = ret.layout.complex_number(cx) {
            match component {
                Numeric::Int(Integer::I8 | Integer::I16 | Integer::I32, _) => {
                    // Return a Complex<{integer}> packed into a single register when that fits.
                    ret.cast_to(Reg { kind: RegKind::Integer, size });
                }
                _ => {
                    // Otherwise pass in 2 registers.
                    let reg = Reg { kind: component.reg_kind(), size: component.size() };
                    ret.cast_to(CastTarget::pair(reg, reg));
                }
            }
            return;
        }

        // Unlike other architectures which return aggregates in registers, MIPS n64 limits the
        // use of float registers to structures (not unions) containing exactly one or two
        // float fields.
        let layout = ret.layout.peel_transparent_wrappers_from_non_1zst(cx);
        if let FieldsShape::Arbitrary { .. } = layout.fields {
            match non_trivial_pair(cx, layout) {
                Some(NonTrivialPair::Single(arg0)) => {
                    if let Some(reg) = float_reg(arg0) {
                        // The inreg attribute forces LLVM to return a struct containing a f128 in
                        // $f0 and $f1 rather than $f0 and $f2, see:
                        // https://github.com/llvm/llvm-project/blob/a81db64570f94c2ca8ac0f598c0b5bba1a7ae59e/llvm/lib/Target/Mips/MipsCallingConv.td#L48-L51
                        ret.cast_to_with_attrs(reg, ArgAttribute::InReg.into());
                        return;
                    }
                }
                Some(NonTrivialPair::OffsetPair(arg0, offset, arg1)) => {
                    if let Some(reg0) = float_reg(arg0)
                        && let Some(reg1) = float_reg(arg1)
                    {
                        ret.cast_to_with_attrs(
                            CastTarget::offset_pair(reg0, offset, reg1),
                            ArgAttribute::InReg.into(),
                        );
                        return;
                    }
                }
                _ => {}
            }
        }

        // Cast to a uniform int structure
        ret.cast_to(Uniform::new(Reg::i64(), size));
    } else {
        ret.make_indirect();
        *offset += cx.data_layout().pointer_size();
    }
}

fn classify_arg<'a, Ty, C>(cx: &C, arg: &mut ArgAbi<'a, Ty>, offset: &mut Size)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    let dl = cx.data_layout();
    let size = arg.layout.size;
    let mut prefix = ArrayVec::new();

    // Detect need for padding
    let align = Ord::clamp(arg.layout.align, dl.i64_align, dl.i128_align);
    let pad_i32 = u8::from(!offset.is_aligned(align));

    let layout = arg.layout.peel_transparent_wrappers_from_non_1zst(cx);

    if !layout.is_aggregate() {
        extend_integer_width_mips(arg, 64);

        // We always pad with an integer, even if the primitive is a float. This
        // is because the N64 ABI puts the n-th argument in the n-th register
        // starting from $4 if it belongs in a GPR and in the n-th register
        // starting from $f12 if it belongs in a FPR.
        // Therefore padding with an integer results in skipping a FPR for the
        // next floating point parameter.
        if let BackendRepr::Scalar(scalar) = layout.backend_repr {
            let kind = RegKind::from_primitive(scalar.primitive());
            arg.cast_to_and_pad_i32(CastTarget::from(Reg { kind, size }), pad_i32);
        }
    } else if layout.pass_indirectly_in_non_rustic_abis(cx) {
        arg.make_indirect();
    } else if let Some(component) = layout.complex_number(cx)
        && !matches!(component, Numeric::Float(Float::F16))
    {
        let slot = dl.pointer_size();
        let curr_offset = offset.align_to(align);

        const NUM_ARG_SLOTS: u64 = 8;

        match component {
            Numeric::Float(Float::F16B) => unreachable!("Complex<f16b> is not C-compatible"),
            Numeric::Float(Float::F16 | Float::X87F80 | Float::PpcF128) => {
                unreachable!("not supported on mips64")
            }
            Numeric::Float(Float::F32 | Float::F64) => {
                // Only pass a Complex<f32>/Complex<f64> in FPRs when two argument slots are free.
                if curr_offset.bytes() / slot.bytes() + 2 <= NUM_ARG_SLOTS {
                    // Both components claim a slot, even a Complex<f32> which could fit in one
                    // slot.
                    //
                    // FIXME(complex_numbers): c-variadic arguments are passed in GPRs, so need a
                    // special carve-out here and Complex<f32> is bitpacked into one 64-bit GPR.
                    *offset = curr_offset + slot * 2;
                    let unit = Reg { kind: RegKind::Float, size: component.size() };
                    let cast_target = CastTarget::from(Uniform::new(unit, size));
                    arg.cast_to(cast_target);
                    return;
                }

                // Otherwise pack it into GPRs (or the stack) like an integer of the same size.
                arg.cast_to_and_pad_i32(Uniform::new(Reg::i64(), size), pad_i32);
            }
            Numeric::Float(Float::F128) => {
                // Complex<f128> is passed in 4 FPRs, but aligned to 16 so may need padding.
                let reg = Reg { kind: RegKind::Float, size: layout.field(cx, 0).size };
                arg.cast_to_and_pad_i32(CastTarget::pair(reg, reg), pad_i32);
            }
            Numeric::Int(Integer::I8 | Integer::I16 | Integer::I32, _) => {
                // Cast Complex<i8> into i16, Complex<i16> to i32, etc.
                let cast_target = CastTarget::from(Reg { kind: RegKind::Integer, size });
                // The inreg attribute makes the bits land in the right (upper) bits on BE targets.
                arg.cast_to(cast_target.with_attrs(ArgAttribute::InReg.into()));
            }
            Numeric::Int(Integer::I64 | Integer::I128, _) => {
                // Complex<i64> and Complex<i128> are passed as 2 separate arguments.
                let cast_target = CastTarget::from(Reg { kind: RegKind::Integer, size });
                arg.cast_to(cast_target);
            }
        }
    } else if arg.is_ignore() {
        if pad_i32 > 0 {
            // Use pointer indirection as padding for over-aligned ZSTs.
            //
            // ZSTs are not passed (they have no data), but may be over-aligned, and when they
            // are aligned to 16 or more, that still matters for register alignment. So, add padding
            // to have the ZST argument start in an even-numbered register.
            //
            // This is (ab)using a mechanism that some other calling conventions use where
            // ZSTs are passed as pointers (to uninitialized memory). This is the least
            // awkward way to fit padding on a ZST into our logic.
            arg.make_indirect_from_ignore();
        }
    } else {
        match layout.fields {
            FieldsShape::Primitive => unreachable!(),
            FieldsShape::Array { .. } => {
                // Arrays are passed indirectly
                arg.make_indirect();
            }
            FieldsShape::Union(_) => {
                // Unions and are always treated as a series of 64-bit integer chunks
            }
            FieldsShape::Arbitrary { .. } => {
                // Structures are split up into a series of 64-bit integer chunks, but any aligned
                // doubles not part of another aggregate are passed as floats.
                let mut last_offset = Size::ZERO;

                'outer: for i in layout.fields.index_by_increasing_offset() {
                    let field = layout.field(cx, i);
                    let offset = layout.fields.offset(i);

                    // We only care about aligned doubles
                    if let BackendRepr::Scalar(scalar) = field.backend_repr {
                        if scalar.primitive() == Primitive::Float(Float::F64) {
                            if offset.is_aligned(dl.f64_align) {
                                // Insert enough integers to cover [last_offset, offset)
                                assert!(last_offset.is_aligned(dl.f64_align));
                                for _ in 0..((offset - last_offset).bits() / 64) {
                                    if prefix.try_push(Reg::i64()).is_err() {
                                        break 'outer;
                                    }
                                }

                                if prefix.try_push(Reg::f64()).is_err() {
                                    break;
                                }
                                last_offset = offset + Reg::f64().size;
                            }
                        }
                    }
                }
            }
        };

        // Extract first 8 chunks as the prefix
        let rest_size = size - Size::from_bytes(8) * prefix.len() as u64;
        arg.cast_to_and_pad_i32(
            CastTarget::prefixed(prefix, Uniform::new(Reg::i64(), rest_size)),
            pad_i32,
        );
    }
    *offset = offset.align_to(align) + size.align_to(align);
}

pub(crate) struct Mips64CallConv {
    offset: Size,
}

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for Mips64CallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    fn new(_cx: &C, _conv: CanonAbi, _c_variadic: bool) -> Self {
        // mips64 argument passing is also affected by the alignment of aggregates.
        // see mips.rs for how the offset is used
        Self { offset: Size::ZERO }
    }

    // Use pointer indirection as padding for over-aligned ZSTs in arguments.
    fn passes_zsts(&self) -> bool {
        true
    }

    fn compute_ret_abi(&mut self, cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        // argument handling doesn't ignore ZSTs but return handling does
        if !ret.is_ignore() && ret.layout.is_sized() {
            classify_ret(cx, ret, &mut self.offset);
        }
    }

    fn compute_arg_abi(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>, _is_vararg: bool) {
        if !arg.layout.is_sized() {
            return;
        }
        classify_arg(cx, arg, &mut self.offset);
    }
}
