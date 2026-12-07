use std::num::NonZeroU32;

use rustc_abi::{
    AddressSpace, Align, BackendRepr, CanonAbi, Float, HasDataLayout, Primitive, Reg, RegKind,
    TyAndLayout, X86Call,
};

use crate::callconv::{
    ArgAbi, ArgAttribute, ArgAttributes, CastTarget, ComputeCallConv, FnAbi, IndirectMode,
    PassMode, TyAbiInterface,
};
use crate::spec::{HasTargetSpec, HasX86AbiOpt, RustcAbi};

/// Is this a struct with a single float field?
fn is_single_fp_element<'a, Ty, C>(mut layout: TyAndLayout<'a, Ty>, cx: &C) -> bool
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    // On X86 over-aligned structs are disqualified.
    let outer_size = layout.layout.size();

    loop {
        // We're only looking for scalar types that are non-ZST.
        layout = layout.peel_transparent_wrappers_from_non_1zst(cx);

        return match layout.backend_repr {
            BackendRepr::Scalar(scalar) => match scalar.primitive() {
                Primitive::Float(float) => float.size() == outer_size,
                Primitive::Bool | Primitive::Int(_, _) | Primitive::Pointer(_) => false,
            },
            BackendRepr::Memory { .. } => {
                // Structs, unions and arrays all qualify.
                if let Some((_idx, field)) = layout.non_zst_field_ignore_alignment(cx) {
                    // NOTE: alignment is not relevant here, checking for 1-ZST is incorrect.
                    layout = field;
                    continue;
                } else {
                    false
                }
            }
            _ => false,
        };
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Flavor {
    General { regparam: Option<NonZeroU32> },
    Fastcall,
    Vectorcall,
}

pub(crate) fn pass_on_x87_floating_point_stack<'a, C, Ty>(cx: &C, arg_abi: &mut ArgAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    let mut cast: CastTarget = match arg_abi.layout.size.bytes() {
        4 => Reg::f32().into(),
        8 => Reg::f64().into(),
        _ => unreachable!("arg must be the size of a `f32` or `f64`"),
    };
    cast.pass_via_x87_floating_point_stack = true;
    // Forward whether the argument is `NoUndef` or not to improve codegen.
    cast.attrs = if let PassMode::Direct(attrs) = arg_abi.mode {
        attrs
    } else if super::layout_is_noundef(arg_abi.layout, cx) {
        ArgAttribute::NoUndef.into()
    } else {
        ArgAttributes::new()
    };
    arg_abi.mode = PassMode::Cast { pad_i32_count: 0, cast: Box::new(cast) };
}

#[derive(Clone, Copy)]
pub(crate) struct X86Options {
    pub flavor: Flavor,
    pub reg_struct_return: bool,
}

impl X86Options {
    pub(crate) fn new<C: HasTargetSpec + HasX86AbiOpt>(cx: &C, conv: CanonAbi) -> Self {
        let flavor = match conv {
            CanonAbi::X86(X86Call::Fastcall) => Flavor::Fastcall,
            CanonAbi::X86(X86Call::Vectorcall) => Flavor::Vectorcall,
            CanonAbi::C | CanonAbi::X86(X86Call::Stdcall) => {
                let regparam = cx.x86_abi_opt().regparm.and_then(NonZeroU32::new);
                Flavor::General { regparam }
            }
            _ => Flavor::General { regparam: None },
        };
        let reg_struct_return = cx.x86_abi_opt().reg_struct_return;
        X86Options { flavor, reg_struct_return }
    }
}

fn classify_ret<'a, Ty, C>(cx: &C, opts: X86Options, ret: &mut ArgAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    if ret.layout.is_x87_f80(cx) {
        ret.cast_to(Reg::x87_f80());
        return;
    }
    // "vectorcall" returns floats in `xmm0`, and soft float also does not use the x87 stack.
    let uses_x87_return = cx.target_spec().rustc_abi != Some(RustcAbi::Softfloat)
        && opts.flavor != Flavor::Vectorcall;
    if ret.layout.is_aggregate() && ret.layout.is_sized() {
        // Returning a structure. Most often, this will use
        // a hidden first argument. On some platforms, though,
        // small structs are returned as integers.
        //
        // Some links:
        // https://www.angelcode.com/dev/callconv/callconv.html
        // Clang's ABI handling is in lib/CodeGen/TargetInfo.cpp
        let t = cx.target_spec();
        if let Some(Float::F16) = ret.layout.complex_float(cx) {
            // `_Complex _Float16` is returned as `<2 x half>`.
            let kind = RegKind::Vector { hint_vector_elem: Primitive::Float(Float::F16) };
            ret.cast_to(Reg { kind, size: ret.layout.size });
        } else if t.abi_return_struct_as_int
            || opts.reg_struct_return
            || ret.layout.is_complex_number(cx)
        {
            // According to Clang, everyone but MSVC returns single-element
            // float aggregates directly in a floating-point register.
            if is_single_fp_element(ret.layout, cx) {
                match ret.layout.size.bytes() {
                    2 => ret.cast_to(Reg::f16()),
                    // The calling convention passes `f32`/`f64` returns via the x87 stack. Tell
                    // the backend to convert to an `x87_f80` manually to avoid LLVM quieting
                    // signalling NaNs when loading/storing to/from the x87 stack.
                    4 | 8 if uses_x87_return => pass_on_x87_floating_point_stack(cx, ret),
                    4 => ret.cast_to(Reg::f32()),
                    8 => ret.cast_to(Reg::f64()),
                    _ => ret.make_indirect(),
                }
            } else {
                match ret.layout.size.bytes() {
                    1 => ret.cast_to(Reg::i8()),
                    2 => ret.cast_to(Reg::i16()),
                    4 => ret.cast_to(Reg::i32()),
                    8 => ret.cast_to(Reg::i64()),
                    _ => ret.make_indirect(),
                }
            }
        } else {
            ret.make_indirect();
        }
    } else if uses_x87_return
        && let BackendRepr::Scalar(scalar) = ret.layout.backend_repr
        && matches!(scalar.primitive(), Primitive::Float(Float::F32 | Float::F64))
    {
        pass_on_x87_floating_point_stack(cx, ret);
    } else {
        ret.extend_integer_width_to(32);
    }
}

fn classify_arg<'a, Ty, C>(cx: &C, arg: &mut ArgAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    let t = cx.target_spec();
    let align_4 = Align::from_bytes(4).unwrap();
    let align_16 = Align::from_bytes(16).unwrap();

    if arg.layout.is_x87_f80(cx) {
        // This branch and cast are not technically required, but it makes the IR more readable.
        arg.cast_to(Reg::x87_f80());
        return;
    } else if arg.layout.is_aggregate() {
        // We need to compute the alignment of the `byval` argument. The rules can be found in
        // `X86_32ABIInfo::getTypeStackAlignInBytes` in Clang's `TargetInfo.cpp`. Summarized
        // here, they are:
        //
        // 1. If the natural alignment of the type is <= 4, the alignment is 4.
        //
        // 2. Otherwise, on Linux, the alignment of any vector type is the natural alignment.
        // This doesn't matter here because we only pass aggregates via `byval`, not vectors.
        //
        // 3. Otherwise, on Apple platforms, the alignment of anything that contains a vector
        // type is 16.
        //
        // 4. If none of these conditions are true, the alignment is 4.

        fn contains_vector<'a, Ty, C>(cx: &C, layout: TyAndLayout<'a, Ty>) -> bool
        where
            Ty: TyAbiInterface<'a, C> + Copy,
        {
            match layout.backend_repr {
                BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. } => false,
                BackendRepr::SimdVector { .. } => true,
                BackendRepr::Memory { .. } => {
                    for i in 0..layout.fields.count() {
                        if contains_vector(cx, layout.field(cx, i)) {
                            return true;
                        }
                    }
                    false
                }
                BackendRepr::SimdScalableVector { .. } => {
                    panic!("scalable vectors are unsupported")
                }
            }
        }

        // FIXME: we handle Complex<f128> below, but in general don't match GCC for aggregates
        // containing f128. E.g. `#[repr(C)] struct Foo(f128)` is not currently ABI-compatible
        // with GCC.

        let byval_align = if arg.layout.align < align_4 {
            // (1.)
            align_4
        } else if !t.is_like_darwin && arg.layout.complex_float(cx) == Some(Float::F128) {
            // GCC aligns `_Complex _Float128` to 16 bytes, like a scalar `f128`.
            align_16
        } else if t.is_like_darwin && contains_vector(cx, arg.layout) {
            // (3.)
            align_16
        } else {
            // (4.)
            align_4
        };

        arg.pass_by_stack_offset(Some(byval_align));
    } else if t.is_like_darwin {
        arg.extend_integer_width_to(32);
    } else {
        // The x86 psABI does not require extension of integer arguments (except for bools to
        // 8 bits). However, Clang prior to version 24 assumes extended arguments. To be
        // compatible with both old Clang and the psABI, extend at the call-site, without
        // assuming extension in the callee.
        arg.extend_integer_width_to_without_assuming_extension(32);
    }
}

pub(crate) struct X86CallConv {
    opts: X86Options,
    inregs: X86InRegs,
}

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for X86CallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec + HasX86AbiOpt,
{
    fn new(cx: &C, conv: CanonAbi, c_variadic: bool) -> Self {
        let opts = X86Options::new(cx, conv);
        X86CallConv { opts, inregs: X86InRegs::new(opts, c_variadic) }
    }

    fn compute_ret_abi(&mut self, cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        classify_ret(cx, self.opts, ret);
    }

    fn compute_arg_abi(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>, _is_vararg: bool) {
        if !arg.layout.is_sized() {
            return;
        }

        if arg.layout.pass_indirectly_in_non_rustic_abis(cx) {
            arg.make_indirect();
        } else {
            classify_arg(cx, arg);
        }

        self.inregs.fill_inregs(cx, arg);
    }
}

/// Mark arguments as InReg like clang does it,
/// so our fastcall/vectorcall is compatible with C/C++ fastcall/vectorcall.
///
/// Clang reference: lib/CodeGen/TargetInfo.cpp
/// See X86_32ABIInfo::shouldPrimitiveUseInReg(), X86_32ABIInfo::updateFreeRegs()
///
/// IsSoftFloatABI is only set to true on ARM platforms,
/// which in turn can't be x86?
pub(crate) struct X86InRegs {
    free_regs: u64,
}

impl X86InRegs {
    pub(crate) fn new(opts: X86Options, c_variadic: bool) -> Self {
        // The number of registers available for argument passing.
        //
        // An `extern "fastcall"` and `extern "vectorcall"` function always have 2 registers available.
        // Otherwise the `regparam` count (in the range 0..=3) determines the number of available
        // registers. If unspecified, no registers are used for argument passing.
        //
        // Functions that take a variable number of arguments continue to be passed all of their
        // arguments on the stack.
        let free_regs = match opts.flavor {
            _ if c_variadic => 0,
            Flavor::Fastcall | Flavor::Vectorcall => 2,
            Flavor::General { regparam: None } => 0,
            Flavor::General { regparam: Some(n) } => u64::from(n.get()),
        };

        X86InRegs { free_regs }
    }

    pub(crate) fn fill_inregs<'a, Ty, C>(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>)
    where
        Ty: TyAbiInterface<'a, C> + Copy,
    {
        if self.free_regs == 0 {
            return;
        }

        let attrs = match arg.mode {
            PassMode::Indirect { ref mut attrs, address_space: _, mode: IndirectMode::Pointer } => {
                if self.free_regs > 0 {
                    self.free_regs -= 1;
                    attrs.set(ArgAttribute::InReg);
                }

                return;
            }
            PassMode::Ignore | PassMode::Indirect { attrs: _, address_space: _, mode: _ } => {
                return;
            }
            PassMode::Cast { .. } if arg.layout.is_x87_f80(cx) => return,
            PassMode::Direct(ref mut attrs) => attrs,
            PassMode::Pair(..)
            | PassMode::IndirectUnsized { attrs: _, meta_attrs: _ }
            | PassMode::Cast { .. } => {
                unreachable!("x86 shouldn't be passing arguments by {:?}", arg.mode)
            }
        };

        // At this point we know this must be a primitive of sorts.
        let unit = arg.layout.homogeneous_aggregate(cx).unwrap().unit().unwrap();
        assert_eq!(unit.size, arg.layout.size);
        if matches!(unit.kind, RegKind::Float | RegKind::Vector { .. }) {
            return;
        }

        let size_in_regs = arg.layout.size.bits().div_ceil(32);

        if size_in_regs == 0 {
            return;
        }

        if size_in_regs > self.free_regs {
            self.free_regs = 0;
            return;
        }

        self.free_regs -= size_in_regs;

        if arg.layout.size.bits() <= 32 && unit.kind == RegKind::Integer {
            attrs.set(ArgAttribute::InReg);
        }

        if self.free_regs == 0 {
            return;
        }
    }
}

pub(crate) fn compute_rust_abi_info<'a, Ty, C>(cx: &C, fn_abi: &mut FnAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    // Avoid returning floats in x87 registers on x86 as loading and storing from x87
    // registers will quiet signalling NaNs. Also avoid using SSE registers since they
    // are not always available (depending on target features).
    if !fn_abi.ret.is_ignore() {
        let has_float = match fn_abi.ret.layout.backend_repr {
            BackendRepr::Scalar(s) => matches!(s.primitive(), Primitive::Float(_)),
            BackendRepr::ScalarPair { a: s1, b: s2, b_offset: _ } => {
                matches!(s1.primitive(), Primitive::Float(_))
                    || matches!(s2.primitive(), Primitive::Float(_))
            }
            _ => false, // anyway not passed via registers on x86
        };
        if has_float {
            if cx.target_spec().rustc_abi == Some(RustcAbi::X86Sse2)
                && fn_abi.ret.layout.backend_repr.is_scalar()
                && fn_abi.ret.layout.size.bits() <= 128
            {
                // This is a single scalar that fits into an SSE register, and the target uses the
                // SSE ABI. We prefer this over integer registers as float scalars need to be in SSE
                // registers for float operations, so that's the best place to pass them around.
                fn_abi.ret.cast_to(Reg::opaque_vector(fn_abi.ret.layout.size));
            } else if fn_abi.ret.layout.size <= Primitive::Pointer(AddressSpace::ZERO).size(cx) {
                // Same size or smaller than pointer, return in an integer register.
                fn_abi.ret.cast_to(Reg { kind: RegKind::Integer, size: fn_abi.ret.layout.size });
            } else {
                // Larger than a pointer, return indirectly.
                fn_abi.ret.make_indirect();
            }
            return;
        }
    }
}
