//@ revisions: local domain global
//@ compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ no-prefer-dynamic

#![crate_type = "rlib"]
#![feature(with_negative_coherence)]

use std::ops::DerefMut;

pub trait Foo {}
impl<T: DerefMut> Foo for T {}
impl<T> Foo for &T {}
