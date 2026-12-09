// Compiler:

// Regression test for <https://github.com/rust-lang/rustc_codegen_gcc/issues/1054>

#![crate_type = "lib"]

pub trait A {}

#[inline(never)]
pub fn with_a(_a: fn() -> dyn A) {}
#[inline(never)]
pub fn with_str(_a: fn() -> str) {}
#[inline(never)]
pub fn with_slice(_a: fn() -> [u8]) {}
#[inline(never)]
pub fn with_higher_ranked(_a: for<'a> fn(&'a u8) -> dyn A) {}
