#![feature(no_core)]
#![no_core]
#![no_std]

extern crate minicore;

// Built into a static library of bitcode, like C built with `clang -emit-llvm`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn bc_helper(p: *mut u32) {
    unsafe { *p = 7 };
}
