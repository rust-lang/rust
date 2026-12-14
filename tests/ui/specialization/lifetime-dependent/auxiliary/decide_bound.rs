//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

pub trait Keep {}
impl Keep for &'static u8 {}

pub fn bounded<T>(_: T) where #[rustc_may_spec] T: Keep {}

pub trait With<'a, U> {}
pub fn with<'a, T, U>() where #[rustc_may_spec] T: With<'a, U> {}

pub struct Wrapper<T>(pub T);
pub struct Pair<T, U>(pub T, pub U);
impl Keep for Pair<u8, u16> {}

pub struct Buffer<const N: usize>;
impl Keep for Buffer<7> {}

pub trait Marker<T> {}
pub struct Conditional<T>(pub T);
impl<T> Keep for Conditional<T> where u8: Marker<T> {}
