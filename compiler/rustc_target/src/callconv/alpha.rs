use rustc_abi::{BackendRepr, CanonAbi, Primitive, Reg, Signedness, TyAbiInterface};

use crate::callconv::{ArgAbi, ArgExtension, ComputeCallConv, PassMode, Uniform};

fn extend_integer<Ty>(arg: &mut ArgAbi<'_, Ty>) {
    if let BackendRepr::Scalar(scalar) = arg.layout.backend_repr
        && let Primitive::Int(integer, _) = scalar.primitive()
        && integer.size().bits() == 32
        && let PassMode::Direct(attrs) = &mut arg.mode
    {
        // The OSF ABI sign-extends both signed and unsigned 32-bit argument items.
        attrs.ext(ArgExtension { signedness: Signedness::Signed, with_assumption: true });
        return;
    }
    arg.extend_integer_width_to(64);
}

pub(crate) struct AlphaCallConv;

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for AlphaCallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
{
    fn new(_cx: &C, _conv: CanonAbi, _c_variadic: bool) -> Self {
        Self
    }

    fn compute_ret_abi(&mut self, _cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        if !ret.layout.is_sized() {
            return;
        }
        // Linux follows the OSF convention: every aggregate returns in memory.
        if ret.layout.is_aggregate() || ret.layout.size.bytes() > 8 {
            ret.make_indirect();
        } else {
            extend_integer(ret);
        }
    }

    fn compute_arg_abi(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>, _is_vararg: bool) {
        if !arg.layout.is_sized() {
            return;
        }
        if arg.layout.pass_indirectly_in_non_rustic_abis(cx) {
            arg.make_indirect();
        } else if arg.layout.is_aggregate() {
            // GCC places the first six argument words in registers and the rest on the stack.
            arg.cast_to(Uniform::new(Reg::i64(), arg.layout.size));
        } else {
            extend_integer(arg);
        }
    }
}
