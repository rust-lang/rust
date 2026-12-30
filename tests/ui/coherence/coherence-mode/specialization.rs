//@ revisions: local domain global inherited
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@[inherited] aux-build: other_domain.rs
//@[local] check-pass
//@[inherited] check-pass

#![crate_type = "rlib"]
#![feature(specialization)]
#![allow(incomplete_features)]

// Specialization means that two overlapping impls *are okay*. And, if we think
// that two impls don't overlap, then we will pick the base impl. However, if a
// downstream crate can write an impl that causes the specialized impl to
// overlap, then that downstream crate can see different behavior than the
// crate defining the specialized impl.

#[cfg(inherited)]
extern crate other_domain;
#[cfg(inherited)]
pub use other_domain::OtherDomainTrait as Marker;
#[cfg(not(inherited))]
pub trait Marker {}

pub trait Value {
    fn value() -> u8;
}

impl<T> Value for T {
    default fn value() -> u8 { 1 }
}

impl<T: Marker> Value for T {
//[domain,global]~^ ERROR conflicting implementations of trait
    fn value() -> u8 { 2 }
}

// This call returns 1. A downstream crate *could* write `impl Marker for () {}`.
// The same call there then returns 2, even though both Value impls are defined here.
pub fn from_upstream() -> u8 {
    <() as Value>::value()
}
