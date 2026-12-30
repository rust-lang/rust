//@ revisions: local domain global complete
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=crate
//@[global] compile-flags: -Zcoherence-mode=crate
//@[complete] compile-flags: -Zcoherence-mode=domain=g
//@ no-prefer-dynamic

#![crate_type = "rlib"]

pub trait Bound {}
pub trait Foo {}

impl<T: Bound> Foo for T {}
