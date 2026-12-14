//@ check-pass
//@ compile-flags: -Znext-solver=globally

// Two impls that *could* overlap each other if not for failing bounds are not
// specialized impls, and we should be sure to not require that the bounds of
// one must be decidable by the other.

#![feature(lifetime_dependent_specialization, negative_impls, with_negative_coherence)]
#![allow(dead_code, incomplete_features)]

trait A {}
trait B {}
impl<T: A> !B for T {}

trait Value: Sized {}
impl<T: A> Value for T {}
impl<T: B> Value for T {}

fn needs_value<T: Value>() {}
fn from_a<T: A>() { needs_value::<T>(); }
fn from_b<T: B>() { needs_value::<T>(); }

fn main() {}
