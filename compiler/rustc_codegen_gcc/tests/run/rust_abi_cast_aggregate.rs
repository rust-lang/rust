// Compiler:
//
// Run-time:
//   status: 0

#![feature(no_core, rustc_private)]
#![no_std]
#![no_core]
#![no_main]

extern crate mini_core;
use mini_core::*;

// The Rust ABI passes and returns `[f32; 2]` in an integer register, but GCC uses an SSE register
// for the array type, so declaring the function with that type breaks calls to and from cg_llvm.
// cg_gcc on both sides would still agree with itself, hence the call through a C function pointer
// using the integer type that rustc casts the array to.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[no_mangle]
extern "Rust" fn swap(values: [f32; 2]) -> [f32; 2] {
    let [first, second] = values;
    [second, first]
}

#[no_mangle]
extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let swap_as_c: extern "C" fn(u64) -> u64 = intrinsics::black_box(intrinsics::transmute(
            swap as extern "Rust" fn([f32; 2]) -> [f32; 2],
        ));
        let values: u64 = intrinsics::transmute([1.0f32, 2.0]);
        let swapped: u64 = intrinsics::transmute([2.0f32, 1.0]);
        if swap_as_c(intrinsics::black_box(values)) != swapped {
            intrinsics::abort_immediate();
        }
    }
    0
}
