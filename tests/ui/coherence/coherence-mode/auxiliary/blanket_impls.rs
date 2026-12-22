//@ compile-flags: -Zcoherence-mode=crate
//@ no-prefer-dynamic

#![crate_type = "rlib"]

pub trait Bound {}
pub trait Foo {}

impl<T: Bound> Foo for T {}
