//@ compile-flags: --crate-type=lib -Clink-dead-code -Znext-solver=globally
#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

pub trait Keep {}
impl Keep for &'static u8 {}

//~ MONO_ITEM fn bounded::<'_>
pub fn bounded<'a>(_: &'a u8)
where
    #[rustc_may_spec]
    &'a u8: Keep,
{
}

pub trait Missing {}

pub fn unreachable<'a>(_: &'a u8)
where
    #[rustc_may_spec]
    &'a u8: Keep,
    &'a u8: Missing,
{
}
