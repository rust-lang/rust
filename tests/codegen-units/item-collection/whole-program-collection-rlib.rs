// Test that -Zwhole-program-collection doesn't codegen anything, especially these types of items
// that without the flag are always collected in the defining crate.

//@ add-minicore
//@ compile-flags: -Zwhole-program-collection

#![crate_type = "rlib"]
#![feature(no_core)]
#![no_core]

extern crate minicore;

#[unsafe(no_mangle)]
pub extern "C" fn no_mangle_fn() {
    generic_fn(0u32);
}

#[used]
static USED_STATIC: u32 = 0;

pub static RUST_STATIC: u32 = 0;

pub fn normal_fn() {}

#[inline(never)]
pub fn normal_inline_never_fn() {}

#[inline(never)]
pub fn generic_fn<T>(t: T) -> T {
    t
}
