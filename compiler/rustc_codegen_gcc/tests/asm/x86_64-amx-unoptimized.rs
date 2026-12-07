//@ assembly-output: emit-asm
//@ only-x86_64
//@ compile-flags: -Copt-level=0

#![crate_type = "lib"]
#![no_std]
#![feature(avx10_target_feature, x86_amx_intrinsics)]

use core::arch::x86_64::*;

// At -O0, tile and immediate-row operands still have to fold to constants for the `i` constraint.
// The stdarch wrappers aren't inlined here, so their instructions can appear in any order.

// CHECK-DAG: tileloadd tmm1, {{\[[a-z0-9]+ *\+ *[a-z0-9]+(\*1)?\]}}
// CHECK-DAG: tdpbssd tmm0, tmm1, tmm2
// CHECK-DAG: tilestored {{\[[a-z0-9]+ *\+ *[a-z0-9]+(\*1)?\]}}, tmm0
// CHECK-DAG: tilemovrow {{zmm[0-9]+}}, tmm3, {{e[a-z]+|r[0-9]+d}}
// CHECK-DAG: tilemovrow {{zmm[0-9]+}}, tmm4, 5
#[no_mangle]
#[target_feature(enable = "amx-tile,amx-int8,amx-avx512,avx10.2")]
pub unsafe fn amx_unoptimized(
    input: *const u8,
    output: *mut u8,
    stride: usize,
    row: u32,
) -> (__m512i, __m512i) {
    _tile_loadd::<1>(input, stride);
    _tile_dpbssd::<0, 1, 2>();
    _tile_stored::<0>(output, stride);
    (_tile_movrow::<3>(row), _tile_movrowi::<4, 5>())
}
