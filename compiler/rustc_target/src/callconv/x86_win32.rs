use rustc_abi::{
    Align, BackendRepr, Float, HasDataLayout, Primitive, Reg, RegKind, TyAbiInterface,
};

use crate::callconv::FnAbi;
use crate::callconv::x86::Flavor;
use crate::spec::{HasTargetSpec, RustcAbi};

pub(crate) fn compute_abi_info<'a, Ty, C>(
    cx: &C,
    fn_abi: &mut FnAbi<'a, Ty>,
    opts: super::x86::X86Options,
) where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout + HasTargetSpec,
{
    if !fn_abi.ret.is_ignore() {
        if fn_abi.ret.layout.is_aggregate() && fn_abi.ret.layout.is_sized() {
            // Returning a structure. Most often, this will use
            // a hidden first argument. On some platforms, though,
            // small structs are returned as integers.
            //
            // Some links:
            // https://www.angelcode.com/dev/callconv/callconv.html
            // Clang's ABI handling is in lib/CodeGen/TargetInfo.cpp
            let t = cx.target_spec();
            // MSVC does not special-case 1-element float aggregates, unlike others.
            // GCC used to apply the SysV rule here, breaking windows-gnu's ABI, but was fixed:
            // - reported in https://gcc.gnu.org/bugzilla/show_bug.cgi?id=82028
            // - fixed in https://gcc.gnu.org/bugzilla/show_bug.cgi?id=85667
            if let Some(Float::F16) = fn_abi.ret.layout.complex_float(cx) {
                // `_Complex _Float16` is returned as `<2 x half>`.
                let kind = RegKind::Vector { hint_vector_elem: Primitive::Float(Float::F16) };
                fn_abi.ret.cast_to(Reg { kind, size: fn_abi.ret.layout.size });
            } else if t.abi_return_struct_as_int || opts.reg_struct_return {
                match fn_abi.ret.layout.size.bytes() {
                    1 => fn_abi.ret.cast_to(Reg::i8()),
                    2 => fn_abi.ret.cast_to(Reg::i16()),
                    4 => fn_abi.ret.cast_to(Reg::i32()),
                    8 => fn_abi.ret.cast_to(Reg::i64()),
                    _ => fn_abi.ret.make_indirect(),
                }
            } else {
                fn_abi.ret.make_indirect();
            }
        } else if cx.target_spec().rustc_abi != Some(RustcAbi::Softfloat)
            && opts.flavor != Flavor::Vectorcall
            && let BackendRepr::Scalar(scalar) = fn_abi.ret.layout.backend_repr
            && matches!(scalar.primitive(), Primitive::Float(Float::F32 | Float::F64))
        {
            super::x86::pass_on_x87_floating_point_stack(cx, &mut fn_abi.ret);
        } else {
            fn_abi.ret.extend_integer_width_to(32);
        }
    }

    // MSVC 2015+ passes the first 3 vector arguments in [XYZ]MM0-2
    // See https://reviews.llvm.org/D72114 for Clang behavior
    let mut remaining_xmm_registers: u32 = match opts.flavor {
        Flavor::General { regparam: Some(_) } => 0,
        Flavor::General { regparam: None } | Flavor::Fastcall => 3,
        Flavor::Vectorcall => 6,
    };

    for arg in fn_abi.args.iter_mut() {
        if arg.is_ignore() || !arg.layout.is_sized() {
            continue;
        }

        if arg.layout.pass_indirectly_in_non_rustic_abis(cx) {
            arg.make_indirect();
            continue;
        }

        let align_4 = Align::from_bytes(4).unwrap();

        if arg.layout.is_adt()
            && let Some(max_repr_align) = arg.layout.max_repr_align
            && max_repr_align > align_4
        {
            // MSVC has special rules for overaligned arguments: https://reviews.llvm.org/D72114.
            // Summarized here:
            // - Arguments with _requested_ alignment > 4 are passed indirectly.
            // - For backwards compatibility, arguments with natural alignment > 4 are still passed
            //   on stack (via `byval`). For example, this includes `double`, `int64_t`,
            //   and structs containing them, provided they lack an explicit alignment attribute.
            assert!(
                arg.layout.align >= max_repr_align,
                "abi alignment {:?} less than requested alignment {max_repr_align:?}",
                arg.layout.align,
            );
            arg.make_indirect();
        } else if arg.layout.is_aggregate() {
            // Alignment of the `byval` argument.
            // The rules can be found in `X86_32ABIInfo::getTypeStackAlignInBytes` in Clang's `TargetInfo.cpp`.
            let byval_align = align_4;
            arg.pass_by_stack_offset(Some(byval_align));
        } else if opts.flavor == Flavor::Vectorcall
            && let BackendRepr::Scalar(scalar) = arg.layout.backend_repr
            && let Primitive::Float(Float::F32 | Float::F64) = scalar.primitive()
        {
            remaining_xmm_registers = remaining_xmm_registers.saturating_sub(1);
        } else if let BackendRepr::SimdVector { .. } = arg.layout.backend_repr {
            if let Some(remaining) = remaining_xmm_registers.checked_sub(1) {
                remaining_xmm_registers = remaining;
            } else {
                arg.make_indirect();
            }
        } else {
            // The Win32 psABI does not require extension of integer arguments (except for bools to
            // 8 bits). However, Clang prior to version 24 assumes extended arguments. To be
            // compatible with both old Clang and the psABI, extend at the call-site, without
            // assuming extension in the callee.
            arg.extend_integer_width_to_without_assuming_extension(32);
        }
    }

    super::x86::fill_inregs(cx, fn_abi, opts);
}
