//@ add-minicore
//@ no-prefer-dynamic
//@ compile-flags: --target x86_64-unknown-linux-gnu -Zwhole-program-collection
//@ needs-llvm-components: x86

#![feature(no_core, rustc_attrs)]
#![crate_type = "rlib"]
#![no_core]

extern crate minicore;

#[unsafe(no_mangle)]
pub extern "C" fn no_mangle_fn() -> u32 {
    1
}

#[rustc_std_internal_symbol]
pub fn std_internal_fn() -> u32 {
    2
}

#[used]
static USED_STATIC: u32 = 3;

#[inline(never)]
pub fn rust_fn() -> u32 {
    4
}
