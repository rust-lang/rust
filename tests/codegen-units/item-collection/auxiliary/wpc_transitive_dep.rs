//@ add-minicore
//@ no-prefer-dynamic
//@ compile-flags: -Zwhole-program-collection

#![crate_type = "rlib"]
#![feature(no_core)]
#![no_core]

extern crate minicore;

// The executable doesn't depend on this crate directly, but it still has to instantiate items
// that may be referenced by name.
#[unsafe(no_mangle)]
pub extern "C" fn transitive_no_mangle_fn() {}

pub fn transitive_rust_fn() {}
