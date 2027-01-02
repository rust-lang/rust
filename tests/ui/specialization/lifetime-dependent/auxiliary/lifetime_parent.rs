//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, trait_alias)]
#![allow(incomplete_features)]

pub trait Value: Sized { fn value() -> u8; }
// Base
impl<T> Value for Box<T> { default fn value() -> u8 { 1 } }

trait BorrowedIter = IntoIterator + Copy;
// Specialized. The metadata keeps the alias as one trait reference and 'a bound
// even after substituting U.
impl<U> Value for Box<U> where for<'a> &'a U: BorrowedIter { fn value() -> u8 { 2 } }
