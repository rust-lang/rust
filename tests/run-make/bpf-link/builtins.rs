#![feature(no_core, compiler_builtins)]
#![no_core]
#![no_std]
#![compiler_builtins]
#![crate_type = "rlib"]

extern crate minicore;

// Fake versions of library calls that `compiler_builtins` defines. Their
// bodies don't matter, only which of them are left in the linked object, and
// that calls to them stay calls.

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn memcpy(dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
    dst
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    dst
}

unsafe extern "C" {
    fn sink(p: *mut [u64; 512]);
}

// Soft-float addition, which BPF code generation never calls. It uses 4 KiB of
// stack, so code generation fails if it is left in.
#[unsafe(no_mangle)]
pub extern "C" fn __adddf3(a: u64, _b: u64) -> u64 {
    let mut a_lot = [0u64; 512];
    unsafe { sink(&raw mut a_lot) };
    a
}
