#![feature(no_core, link_cfg)]
#![no_core]
#![no_std]
#![crate_type = "rlib"]

extern crate minicore;

// rustc copies the members of a bundled library into the rlib, but keeps it as an archive with
// `+whole-archive` or a `cfg`.
#[cfg_attr(loose, link(name = "bc_helper", kind = "static"))]
#[cfg_attr(packed, link(name = "bc_helper", kind = "static", modifiers = "+whole-archive"))]
#[cfg_attr(unbundled, link(name = "bc_helper", kind = "static", modifiers = "-bundle"))]
#[cfg_attr(cfg_false, link(name = "bc_helper", kind = "static", cfg(target_arch = "x86_64")))]
unsafe extern "C" {
    fn bc_helper(p: *mut u32);
}

#[inline]
pub fn helper(p: *mut u32) {
    unsafe { bc_helper(p) }
}
