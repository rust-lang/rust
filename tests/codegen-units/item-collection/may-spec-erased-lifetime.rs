//@ compile-flags: --crate-type=lib -Clink-dead-code -Znext-solver=globally

// Item collection must retain a function when a MaySpec obligation is ambiguous.

#![feature(lifetime_dependent_specialization, type_alias_impl_trait, where_clause_attrs)]
#![allow(incomplete_features)]

pub trait Keep {}

pub type Hidden<'a> = impl Sized;

//~ MONO_ITEM fn hide
#[define_opaque(Hidden)]
pub fn hide<'a>(x: &'a u8) -> Hidden<'a> {
    x
}

//~ MONO_ITEM fn bounded::<'_>
pub fn bounded<'a>(_: &'a u8)
where
    #[rustc_may_spec]
    Hidden<'a>: Keep,
{
}

pub trait Missing {}

pub fn unreachable<'a>(_: &'a u8)
where
    #[rustc_may_spec]
    Hidden<'a>: Keep,
    &'a u8: Missing,
{
}
