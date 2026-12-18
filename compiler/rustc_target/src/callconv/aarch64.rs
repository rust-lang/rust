use std::iter;

use rustc_abi::{
    AbiPrimitive, AbiShape, AbiType, CanonAbi, HasDataLayout, Signedness, Size, TyAbiInterface,
};

use crate::callconv::{
    ArgAbi, ArgExtension, ComputeCallConv, FnAbi, PassMode, Reg, RegKind, Uniform,
};
use crate::spec::{Arch, HasTargetSpec, RustcAbi, Target};

/// Indicates the variant of the AArch64 ABI we are compiling for.
/// Used to accommodate Apple and Microsoft's deviations from the usual AAPCS ABI.
///
/// Corresponds to Clang's `AArch64ABIInfo::ABIKind`.
#[derive(Copy, Clone, Debug, PartialEq)]
enum AbiKind {
    AAPCS,
    DarwinPCS,
    Win64,
}

#[tracing::instrument(skip(cx), level = "debug")]
fn homogeneous_aggregate(
    cx: &(impl HasDataLayout + HasTargetSpec),
    shape: &AbiShape,
    size: Size,
) -> Option<Uniform> {
    let unit = shape.homogeneous_aggregate().ok()?.unit()?;

    // Ensure we have at most four uniquely addressable members.
    if size > unit.size.checked_mul(4, cx).unwrap() {
        return None;
    }

    let valid_unit = match unit.kind {
        RegKind::Integer => false,
        RegKind::PpcF128 => unreachable!(),
        // The softfloat ABI treats floats like integers, so they
        // do not get homogeneous aggregate treatment.
        RegKind::Float => cx.target_spec().rustc_abi != Some(RustcAbi::Softfloat),
        RegKind::Vector { .. } => unit.size.bits() == 64 || unit.size.bits() == 128,
    };

    valid_unit.then_some(Uniform::consecutive(unit, size))
}

fn cast_softfloat_scalar<Ty>(arg: &mut ArgAbi<'_, Ty>, primitive: Option<AbiPrimitive>) {
    // Do *not* use the float registers for passing arguments, as that would make LLVM pick the ABI
    // and its choice depends on whether `neon` instructions are enabled. Instead, we follow the
    // AAPCS "softfloat" ABI, which specifies that floats should be passed as equivalently-sized
    // integers. Nominally this only exists for "R" profile chips, but sometimes people don't want
    // to use hardfloats even if the hardware supports them, so we do this for all softfloat
    // targets.
    if let Some(AbiPrimitive::Float(_, size, _)) = primitive {
        arg.cast_to(Reg { kind: RegKind::Integer, size });
    }
}

fn rust_softfloat_abi<'a, Ty, C>(cx: &C, target: &Target, arg: &mut ArgAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
{
    if !matches!(arg.mode, PassMode::Direct(_) | PassMode::Pair(..)) {
        return;
    }

    let AbiType::Shape { shape, .. } = AbiType::new(cx, arg.layout) else {
        return;
    };
    if matches!(arg.mode, PassMode::Direct(_)) {
        cast_softfloat_scalar(arg, shape.scalar_primitive());
        return;
    }
    if !shape.contains_float_scalar() {
        return;
    }
    let Some(size) = shape.fixed_size() else {
        return;
    };

    // This case can only be reached for the Rust ABI, so we can do whatever we want here as
    // long as it does not depend on target features (i.e., as long as we do not use float
    // registers). So we pass small things in integer registers and large things via pointer
    // indirection. This means we lose the nice "pass it as two arguments" optimization, but we
    // currently have no way to combine a `PassMode::Cast` with that optimization (and we
    // need a cast since we want to pass the float as an int).
    if size.bits() <= target.pointer_width.into() {
        arg.cast_to(Reg { kind: RegKind::Integer, size });
    } else {
        arg.make_indirect();
    }
}

#[tracing::instrument(skip(cx), level = "debug")]
fn classify<'a, Ty, C>(cx: &C, arg: &mut ArgAbi<'a, Ty>, kind: AbiKind, is_ret: bool)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    let AbiType::Shape { shape, pass_indirectly_in_non_rustic_abis } = AbiType::new(cx, arg.layout)
    else {
        return;
    };
    let Some(size) = shape.fixed_size() else {
        return;
    };

    if !is_ret && pass_indirectly_in_non_rustic_abis {
        arg.make_indirect();
        return;
    }

    if let PassMode::Direct(attrs) = &mut arg.mode {
        let primitive = shape.scalar_primitive();
        if kind == AbiKind::DarwinPCS {
            // Darwin extends narrow integer arguments and returns to 32 bits.
            // See also: <https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms#Pass-Arguments-to-Functions-Correctly>
            match primitive {
                Some(AbiPrimitive::Int(is_signed, size, _)) if size.bits() < 32 => {
                    attrs.ext(ArgExtension {
                        signedness: if is_signed {
                            Signedness::Signed
                        } else {
                            Signedness::Unsigned
                        },
                        with_assumption: true,
                    });
                }
                Some(AbiPrimitive::Bool) => {
                    attrs.ext(ArgExtension {
                        signedness: Signedness::Unsigned,
                        with_assumption: true,
                    });
                }
                _ => {}
            }
        }
        if cx.target_spec().rustc_abi == Some(RustcAbi::Softfloat) {
            cast_softfloat_scalar(arg, primitive);
        }
        return;
    }

    if let Some(uniform) = homogeneous_aggregate(cx, &shape, size) {
        arg.cast_to(uniform);
        return;
    }
    let align = if kind == AbiKind::AAPCS {
        // When passing small aggregates by value, the AAPCS ABI mandates using the unadjusted
        // alignment of the type (not including `repr(align)`).
        // This matches behavior of `AArch64ABIInfo::classifyArgumentType` in Clang.
        // See: <https://github.com/llvm/llvm-project/blob/5e691a1c9b0ad22689d4a434ddf4fed940e58dec/clang/lib/CodeGen/TargetInfo.cpp#L5816-L5823>
        arg.layout.unadjusted_abi_align
    } else {
        arg.layout.align
    };
    if size.bits() <= 128 {
        if !is_ret && align.bits() == 128 {
            arg.cast_to(Uniform::new(Reg::i128(), size));
        } else {
            arg.cast_to(Uniform::new(Reg::i64(), size));
        }
        return;
    }
    arg.make_indirect();
}

pub(crate) struct AArch64CallConv {
    kind: AbiKind,
}

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for AArch64CallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    fn new(cx: &C, _conv: CanonAbi, _c_variadic: bool) -> Self {
        let kind = if cx.target_spec().is_like_darwin {
            AbiKind::DarwinPCS
        } else if cx.target_spec().is_like_windows {
            AbiKind::Win64
        } else {
            AbiKind::AAPCS
        };
        AArch64CallConv { kind }
    }

    fn compute_ret_abi(&mut self, cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        classify(cx, ret, self.kind, true);
    }

    fn compute_arg_abi(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>, is_vararg: bool) {
        // On Arm64EC the variadic portion of a c-variadic call follows the MS x64 ABI:
        // "Any argument that doesn't fit in 8 bytes, or is not 1, 2, 4, or 8 bytes, must
        // be passed by reference".
        if cx.target_spec().arch == Arch::Arm64EC && is_vararg {
            let size = arg.layout.size.bytes();
            if size > 8 || !size.is_power_of_two() {
                arg.make_indirect();
                return;
            }
        }

        classify(cx, arg, self.kind, false);
    }
}

pub(crate) fn compute_rust_abi_info<'a, Ty, C>(cx: &C, fn_abi: &mut FnAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    let target = cx.target_spec();
    if target.rustc_abi == Some(RustcAbi::Softfloat) {
        for arg in fn_abi.args.iter_mut().chain(iter::once(&mut fn_abi.ret)) {
            rust_softfloat_abi(cx, target, arg);
        }
    }
}
