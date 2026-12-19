//@ add-minicore
//@ compile-flags: -Cno-prepopulate-passes -Copt-level=0
//
//@ revisions: linux linux-be win
//@[linux] compile-flags: --target aarch64-unknown-linux-gnu
//@[linux-be] compile-flags: --target aarch64_be-unknown-linux-gnu
//@[win] compile-flags: --target aarch64-pc-windows-msvc
//
//@ needs-llvm-components: aarch64

// Test that homogeneous aggregates are passed and returned with the correct ABI.

#![feature(no_core, lang_items)]
#![crate_type = "lib"]
#![no_core]

extern crate minicore;
use minicore::simd::*;
use minicore::*;

// A singleton homogeneous float aggregate.
#[repr(C)]
pub struct Hfa1 {
    pub a: f32,
}

// NOTE: on aarch64_be `[1 x float]` is not abi-compatible with a bare `float`.
// CHECK: define void @test_hfa1([1 x float] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hfa1(a: Hfa1) {
    hint::black_box(a);
}

// A homogeneous float aggregate.
#[repr(C)]
pub struct Hfa2 {
    pub a: f32,
    pub b: f32,
}

// CHECK: define void @test_hfa2([2 x float] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hfa2(a: Hfa2) {
    hint::black_box(a);
}

// Fields can be vectors too.
#[repr(C)]
pub struct Hfa2V2F64 {
    pub a: f64x2,
    pub b: f64x2,
}

// CHECK: define void @test_hfa_2_f64x2([2 x <2 x double>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hfa_2_f64x2(a: Hfa2V2F64) {
    hint::black_box(a);
}

#[repr(C)]
pub struct Hfa2V2U64 {
    pub a: u64x2,
    pub b: u64x2,
}

// CHECK: define void @test_hfa_2_u64x2([2 x <16 x i8>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hfa_2_u64x2(a: Hfa2V2U64) {
    hint::black_box(a);
}

#[repr(C)]
pub struct Hfa2V2F32 {
    pub a: f32x2,
    pub b: f32x2,
}

// CHECK: define void @test_hfa_2_f32x2([2 x <2 x float>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hfa_2_f32x2(a: Hfa2V2F32) {
    hint::black_box(a);
}

#[repr(C)]
pub struct Hfa4V2F64 {
    pub a: f64x2,
    pub b: f64x2,
    pub c: f64x2,
    pub d: f64x2,
}

// CHECK: define void @test_hfa_4_f64x2([4 x <2 x double>] %0)
#[unsafe(no_mangle)]
#[target_feature(enable = "neon")]
pub extern "C" fn test_hfa_4_f64x2(a: Hfa4V2F64) {
    hint::black_box(a);
}

// The element type of a vector does not matter for homogeneity.
#[repr(C)]
pub struct Hva2Mixed {
    pub data: f32x4,
    pub mask: i32x4,
}

// CHECK: define void @test_hva_2_mixed([2 x <4 x float>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hva_2_mixed(a: Hva2Mixed) {
    hint::black_box(a);
}

// CHECK: define [2 x <4 x float>] @test_hva_2_mixed_ret([2 x <4 x float>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hva_2_mixed_ret(a: Hva2Mixed) -> Hva2Mixed {
    a
}

// Vectors of the same size with different lane counts also form one unit.
#[repr(C)]
pub struct Hva2MixedLanes {
    pub a: f32x4,
    pub b: f64x2,
}

// CHECK: define void @test_hva_2_mixed_lanes([2 x <4 x float>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hva_2_mixed_lanes(a: Hva2MixedLanes) {
    hint::black_box(a);
}

#[repr(C)]
pub union HvaUnionMixed {
    pub f: f32x4,
    pub i: i32x4,
}

// CHECK: define void @test_hva_union_mixed([1 x <4 x float>] %0)
#[unsafe(no_mangle)]
pub extern "C" fn test_hva_union_mixed(a: HvaUnionMixed) {
    hint::black_box(a);
}
