#![feature(no_core, rustc_attrs)]
#![no_core]
#![no_std]
#![crate_type = "rlib"]

extern crate minicore;

/// Like rustc's own internal symbols, such as the panic handler. Kept out of
/// line, so that it shows up in the linked object.
#[rustc_std_internal_symbol]
#[inline(never)]
pub fn internal_helper(p: *mut u32) -> u32 {
    unsafe { *p }
}
