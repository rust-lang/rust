//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, type_alias_impl_trait, where_clause_attrs)]
#![allow(incomplete_features)]

pub trait Marker {}
pub type Hidden<'a> = impl Sized;

pub trait Project<'a> {
    type Output;
}
impl<'a> Project<'a> for () {
    type Output = Hidden<'a>;
}

#[inline(never)]
pub fn first<'a>(bytes: &'a [u8]) -> u8
where
    #[rustc_may_spec] <() as Project<'a>>::Output: Marker,
{
    bytes[0]
}

fn forward<'a, T>(bytes: &'a [u8]) -> u8
where
    (): Project<'a, Output = T>,
    #[rustc_may_spec] T: Marker,
{
    // The equality lets us forward the marker even though the projected type is opaque.
    first::<'a>(bytes)
}

#[define_opaque(Hidden)]
pub fn split_first<'a, const N: usize>(bytes: &'a [u8; N]) -> (u8, Hidden<'a>) {
    let rest: Hidden<'a> = &bytes[1..];
    // Here the hidden type is known, and `&[u8]` has no `Marker` impl for any lifetime.
    (forward::<'a, &'a [u8]>(bytes), rest)
}
