// Compiler:

// GCC requires these arguments to be immediates, even without optimizations. A backend that stores
// the result of an operation or a cast on constants in a variable fails to compile this.

#![feature(link_llvm_intrinsics, repr_simd, simd_ffi)]
#![allow(internal_features)]
#![crate_type = "lib"]
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;
use std::mem::transmute;

#[repr(simd)]
#[derive(Clone, Copy)]
pub struct Bytes([i8; 16]);

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.x86.sse42.pcmpistri128"]
    fn pcmpistri128(left: Bytes, right: Bytes, immediate: i8) -> i32;
}

/// The standard library computes the arguments of the prefetch from the hint.
pub unsafe fn prefetch(pointer: *const i8) {
    unsafe {
        _mm_prefetch::<_MM_HINT_T0>(pointer);
        _mm_prefetch::<_MM_HINT_ET0>(pointer);
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn compare<const IMMEDIATE: i32>(left: Bytes, right: Bytes) -> i32 {
    unsafe {
        pcmpistri128(left, right, IMMEDIATE as i8)
            + pcmpistri128(left, right, transmute::<u8, i8>(IMMEDIATE as u8))
            + pcmpistri128(left, right, (IMMEDIATE & 0x7f) as i8)
            + pcmpistri128(left, right, (IMMEDIATE | 4) as i8)
            + pcmpistri128(left, right, (IMMEDIATE ^ 4) as i8)
            + pcmpistri128(left, right, (IMMEDIATE << 1) as i8)
            + pcmpistri128(left, right, (IMMEDIATE >> 1) as i8)
            + pcmpistri128(left, right, (IMMEDIATE == 1) as i8)
            + pcmpistri128(left, right, (!IMMEDIATE & 0x7f) as i8)
            + pcmpistri128(left, right, -(-IMMEDIATE) as i8)
    }
}

#[target_feature(enable = "sse4.2")]
pub unsafe fn compare_strings(left: Bytes, right: Bytes) -> i32 {
    unsafe { compare::<8>(left, right) }
}
