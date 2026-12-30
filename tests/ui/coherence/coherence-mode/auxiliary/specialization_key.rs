//@ revisions: local domain global
//@ compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: specialization_impls.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate specialization_impls;
use specialization_impls::Value;

pub struct Key;

pub fn from_upstream() -> u8 {
    Key::value()
}
