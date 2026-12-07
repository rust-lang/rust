//! Check that we don't try to generate code for intrinsics without
//! a fallback body, even when link-dead-code is active.

//@ compile-flags: -Clink-dead-code
//@ build-pass

#![feature(intrinsics, rustc_attrs)]
#![crate_type = "lib"]

#[rustc_intrinsic]
pub fn breakpoint();
