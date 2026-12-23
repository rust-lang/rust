//@ check-pass
//@ edition: 2024
//@ compile-flags: --crate-type=lib

#![no_std]

use core::fmt::Debug;
use core::hash::{Hash, Hasher};

#[derive(Clone, Copy, Default, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub struct Wrapper<T = u8>(T);

#[derive(Clone, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub struct Borrowed<'a, T, const N: usize>(pub &'a [T; N]);

pub fn check<T: Copy + Default + Debug + Hash + Ord, H: Hasher>(x: Wrapper<T>, h: &mut H) {
    let y = x;
    let _ = x.clone();
    let _ = x == y;
    let _ = x.partial_cmp(&y);
    let _ = x.cmp(&y);
    x.hash(h);
    let _: Wrapper<T> = Default::default();
    let _: &dyn Debug = &x;
}

pub fn borrowed<T: Hash, H: Hasher, const N: usize>(x: Borrowed<'_, T, N>, h: &mut H) {
    x.hash(h);
}

#[derive(Default)]
pub enum Maybe<T> {
    #[default]
    Empty,
    Value(T),
}

pub fn empty<T>() -> Maybe<T> {
    Maybe::default()
}

pub trait Source {
    type Item;
}

#[derive(Clone)]
pub struct Projected<T: Source>(pub T::Item);

pub fn projected<T: Source + Clone>(x: Projected<T>) -> Projected<T>
where
    T::Item: Clone,
{
    x.clone()
}

pub fn method_binders<'x, T: 'x + Clone + Ord + Hash + Debug, H: Hasher>() {
    type B<'a, U> = Borrowed<'a, U, 1>;
    let _: for<'a> fn(&'a B<'x, T>) -> B<'x, T> = B::clone;
    let _: for<'a, 'b> fn(&'a B<'x, T>, &'b B<'x, T>) -> bool = B::eq;
    let _: for<'a, 'b> fn(&'a B<'x, T>, &'b B<'x, T>) -> core::cmp::Ordering = B::cmp;
    let _: for<'a, 'b> fn(&'a B<'x, T>, &'b B<'x, T>) -> Option<core::cmp::Ordering> =
        B::partial_cmp;
    let _: for<'a, 'b> fn(&'a B<'x, T>, &'b mut H) = B::hash::<H>;
    let _: for<'a, 'b, 'c> fn(&'a B<'x, T>, &'b mut core::fmt::Formatter<'c>) -> core::fmt::Result =
        B::fmt;
    let _: fn() -> Maybe<T> = Maybe::default;
}

#[derive(Clone, Hash)]
pub struct WithDefaults<'a, T: 'a = u8, const N: usize = 1>(pub &'a [T; N]);

#[derive(Clone)]
pub union Marker<T> {
    pub field: core::marker::PhantomData<T>,
}

impl<T: Clone> Copy for Marker<T> {}

pub fn clone_union<T: Clone>(value: Marker<T>) -> Marker<T> {
    value.clone()
}
