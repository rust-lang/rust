// Compiler:
//
// Run-time:
//   status: 0
//   stdout: 2130

// Calls an `extern "C"` function taking a large struct by value (passed byval on the stack)
// through a function pointer, with scalar arguments before and after it, to check that the
// on-stack parameters are handled correctly on calls through function pointers.

#![feature(no_core, rustc_private)]
#![no_std]
#![no_core]
#![no_main]

extern crate mini_core;
use mini_core::*;

#[repr(C)]
struct Big {
    a: isize,
    b: isize,
    c: isize,
    d: isize,
}

#[inline(never)]
extern "C" fn sum(x: isize, big: Big, y: isize) -> isize {
    // Each value gets a different weight, so mixed-up fields or arguments change the result.
    big.a + 2 * big.b + 3 * big.c + 4 * big.d + 100 * x + 1000 * y
}

#[inline(never)]
fn call_func(
    func: extern "C" fn(isize, Big, isize) -> isize,
    x: isize,
    big: Big,
    y: isize,
) -> isize {
    func(x, big, y)
}

#[no_mangle]
extern "C" fn main(argc: i32, _argv: *const *const u8) -> i32 {
    // Derive the values from `argc` (1 when run without arguments) so they aren't constants.
    let n = argc as isize;
    let big = Big { a: n, b: n + 1, c: n + 2, d: n + 3 };
    // `black_box` hides the target from GCC, so the call stays indirect even at -O3
    // (otherwise IPA-CP could turn it into a direct call to `sum`).
    let func = intrinsics::black_box(sum as extern "C" fn(isize, Big, isize) -> isize);
    let result = call_func(func, n, big, n + 1);
    unsafe {
        libc::printf(b"%ld\n\0" as *const u8 as *const i8, result);
    }
    0
}
