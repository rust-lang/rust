//@ add-minicore
//@ no-prefer-dynamic
//@ compile-flags: -Zwhole-program-collection

#![crate_type = "rlib"]
#![feature(no_core)]
#![no_core]

extern crate minicore;

#[inline]
pub fn inlined() {}

#[inline(always)]
pub fn always_inlined() {}

pub fn generic<T>(t: T) -> T {
    t
}
