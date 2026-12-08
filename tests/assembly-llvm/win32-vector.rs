//@ add-minicore
//@ assembly-output: emit-asm
//@ compile-flags: --target i686-pc-windows-msvc -Copt-level=3
//@ needs-llvm-components: x86
#![crate_type = "lib"]
#![feature(no_core, abi_vectorcall)]
#![no_core]

// Check that the first N vector arguments are passed in vector registers, later ones in memory.
// What N is depends on the calling convention: usually it is 3, but it is 6 for vectorcall.
// See the x86_win32 callconv code for the details.

extern crate minicore;
use minicore::simd::{f32x4, f32x8};
use minicore::*;

// CHECK-LABEL: cdecl_f32x4_1
#[unsafe(no_mangle)]
pub extern "cdecl" fn cdecl_f32x4_1(a: f32x4, _: f32x4, _: f32x4, _: f32x4, sink: &mut f32x4) {
    // CHECK: movl 8(%esp), %eax
    // CHECK-NEXT: movups %xmm0, (%eax)
    // CHECK-NEXT: retl
    *sink = a;
}

// CHECK-LABEL: cdecl_f32x4_3
#[unsafe(no_mangle)]
pub extern "cdecl" fn cdecl_f32x4_3(_: f32x4, _: f32x4, c: f32x4, _: f32x4, sink: &mut f32x4) {
    // CHECK: movl 8(%esp), %eax
    // CHECK-NEXT: movups %xmm2, (%eax)
    // CHECK-NEXT: retl
    *sink = c;
}

// CHECK-LABEL: cdecl_f32x4_4
#[unsafe(no_mangle)]
pub extern "cdecl" fn cdecl_f32x4_4(_: f32x4, _: f32x4, _: f32x4, d: f32x4, sink: &mut f32x4) {
    // CHECK: movl 4(%esp), %ecx
    // CHECK-NEXT: movl 8(%esp), %eax
    // CHECK-NEXT: movaps (%ecx), %xmm0
    // CHECK-NEXT: movups %xmm0, (%eax)
    // CHECK-NEXT: retl
    *sink = d;
}

// CHECK-LABEL: cdecl_f32x8_1
#[unsafe(no_mangle)]
#[target_feature(enable = "avx")]
pub extern "cdecl" fn cdecl_f32x8_1(a: f32x8, sink: &mut f32x8) {
    // CHECK: movl 4(%esp), %eax
    // CHECK-NEXT: vmovups %ymm0, (%eax)
    // CHECK-NEXT: vzeroupper
    // CHECK-NEXT: retl
    *sink = a;
}

// CHECK-LABEL: fastcall_f32x4_3
#[unsafe(no_mangle)]
pub extern "fastcall" fn fastcall_f32x4_3(
    _: f32x4,
    _: f32x4,
    c: f32x4,
    _: f32x4,
    sink: &mut f32x4,
) {
    // CHECK: movups %xmm2, (%edx)
    // CHECK-NEXT: retl
    *sink = c;
}

// CHECK-LABEL: fastcall_f32x4_4
#[unsafe(no_mangle)]
pub extern "fastcall" fn fastcall_f32x4_4(
    _: f32x4,
    _: f32x4,
    _: f32x4,
    d: f32x4,
    sink: &mut f32x4,
) {
    // CHECK: movaps (%ecx), %xmm0
    // CHECK-NEXT: movups %xmm0, (%edx)
    // CHECK-NEXT: retl
    *sink = d;
}

// CHECK-LABEL: vectorcall_f32x4_6
#[unsafe(no_mangle)]
pub extern "vectorcall" fn vectorcall_f32x4_6(
    _: f32x4,
    _: f32x4,
    _: f32x4,
    _: f32x4,
    _: f32x4,
    f: f32x4,
    _: f32x4,
    sink: &mut f32x4,
) {
    // CHECK: movups  %xmm5, (%edx)
    // CHECK-NEXT: retl
    *sink = f;
}

// CHECK-LABEL: vectorcall_f32x4_7
#[unsafe(no_mangle)]
pub extern "vectorcall" fn vectorcall_f32x4_7(
    _: f32x4,
    _: f32x4,
    _: f32x4,
    _: f32x4,
    _: f32x4,
    _: f32x4,
    g: f32x4,
    sink: &mut f32x4,
) {
    // CHECK: movaps  (%ecx), %xmm0
    // CHECK-NEXT: movups  %xmm0, (%edx)
    // CHECK-NEXT: retl
    *sink = g;
}

// CHECK-LABEL: fastcall_float_does_not_use_vector_reg
#[unsafe(no_mangle)]
pub extern "fastcall" fn fastcall_float_does_not_use_vector_reg(
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    g: f32x4,
    sink: &mut f32x4,
) {
    // CHECK: movups %xmm0, (%ecx)
    // CHECK-NEXT: retl
    *sink = g;
}

// CHECK-LABEL: vectorcall_float_uses_vector_reg
#[unsafe(no_mangle)]
pub extern "vectorcall" fn vectorcall_float_uses_vector_reg(
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    g: f32x4,
    sink: &mut f32x4,
) {
    // CHECK: movaps  (%ecx), %xmm0
    // CHECK-NEXT: movups  %xmm0, (%edx)
    // CHECK-NEXT: retl
    *sink = g;
}
