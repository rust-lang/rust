// Compiler:
//
// Run-time:
//   status: 0

#![feature(core_intrinsics, f16, repr_simd)]
#![allow(internal_features)]

use std::hint::black_box;

#[repr(simd)]
#[derive(Clone, Copy)]
struct Half4([f16; 4]);

fn main() {
    // Check both zeros, a finite value, and preservation of the NaN payload.
    let bits = black_box([0x0000u16, 0x8000, 0x3c00, 0x7e01]);
    let input = Half4(bits.map(f16::from_bits));
    let result = unsafe { std::intrinsics::simd::simd_neg(input) };
    let actual: [u16; 4] = unsafe { std::mem::transmute(result) };
    assert_eq!(actual, bits.map(|lane| lane ^ 0x8000));
}
