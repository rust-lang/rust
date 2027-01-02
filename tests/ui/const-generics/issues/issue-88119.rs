//@ check-pass
//@ compile-flags: -Znext-solver=coherence
#![allow(incomplete_features)]
#![feature(const_trait_impl, generic_const_exprs)]

const trait ConstName {
    const NAME_BYTES: &'static [u8];
}

const impl ConstName for u8 {
    const NAME_BYTES: &'static [u8] = b"u8";
}

const fn name_len<T: ?Sized + ConstName>() -> usize {
    T::NAME_BYTES.len()
}

const impl<T: ?Sized + ConstName> ConstName for &T
where
    [(); name_len::<T>()]:,
{
    const NAME_BYTES: &'static [u8] = b"&T";
}

const impl<T: ?Sized + ConstName> ConstName for &mut T
where
    [(); name_len::<T>()]:,
{
    const NAME_BYTES: &'static [u8] = b"&mut T";
}

pub const ICE_1: &'static [u8] = <&&mut u8 as ConstName>::NAME_BYTES;
pub const ICE_2: &'static [u8] = <&mut &u8 as ConstName>::NAME_BYTES;

fn main() {}
