//@ compile-flags: -Zcoherence-mode=domain=g
//@ aux-build: blanket_impls.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate blanket_impls;

pub struct Key;
impl blanket_impls::Foo for Key {}
