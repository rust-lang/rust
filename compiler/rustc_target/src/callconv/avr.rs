//! LLVM-frontend specific AVR calling convention implementation.

use rustc_abi::{CanonAbi, Reg, TyAbiInterface};

use crate::callconv::{ArgAbi, ComputeCallConv, Uniform};

fn classify_ret_ty<Ty>(ret: &mut ArgAbi<'_, Ty>) {
    if ret.layout.is_aggregate() {
        if ret.layout.size.bytes() <= 8 {
            // Using i16 units when possible generates better code.
            let unit =
                if ret.layout.size.bytes().is_multiple_of(2) { Reg::i16() } else { Reg::i8() };
            ret.cast_to(Uniform::new(unit, ret.layout.size));
        } else {
            ret.make_indirect();
        }
    }
}

fn classify_arg_ty<'a, Ty, C>(cx: &C, arg: &mut ArgAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
{
    if !arg.layout.is_sized() {
        // Not touching this...
        return;
    }
    if arg.layout.pass_indirectly_in_non_rustic_abis(cx) {
        arg.make_indirect();
        return;
    }

    if arg.layout.is_aggregate() {
        // Using i16 units when possible generates better code.
        let unit = if arg.layout.size.bytes().is_multiple_of(2) { Reg::i16() } else { Reg::i8() };
        arg.cast_to(Uniform::new(unit, arg.layout.size))
    }
}

pub(crate) struct AvrCallConv;

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for AvrCallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
{
    fn new(_cx: &C, _conv: CanonAbi, _c_variadic: bool) -> Self {
        Self
    }

    fn compute_ret_abi(&mut self, _cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        classify_ret_ty(ret);
    }

    fn compute_arg_abi(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>, _is_vararg: bool) {
        classify_arg_ty(cx, arg);
    }
}
