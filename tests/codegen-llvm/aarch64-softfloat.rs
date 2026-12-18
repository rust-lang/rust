//@ add-minicore
//@ compile-flags: --target aarch64-unknown-none-softfloat -Zmerge-functions=disabled
//@ needs-llvm-components: aarch64
#![crate_type = "lib"]
#![feature(no_core, lang_items)]
#![no_core]

extern crate minicore;
use minicore::*;

// CHECK: i64 @pass_f64_C(i64 {{[^,]*}})
#[no_mangle]
extern "C" fn pass_f64_C(x: f64) -> f64 {
    x
}

// CHECK: i64 @pass_f32_pair_C(i64 {{[^,]*}})
#[no_mangle]
extern "C" fn pass_f32_pair_C(x: (f32, f32)) -> (f32, f32) {
    x
}

// CHECK: [2 x i64] @pass_f64_pair_C([2 x i64] {{[^,]*}})
#[no_mangle]
extern "C" fn pass_f64_pair_C(x: (f64, f64)) -> (f64, f64) {
    x
}

// CHECK: i64 @pass_f64_Rust(i64 {{[^,]*}})
#[no_mangle]
fn pass_f64_Rust(x: f64) -> f64 {
    x
}

// CHECK: i64 @pass_f32_pair_Rust(i64 {{[^,]*}})
#[no_mangle]
fn pass_f32_pair_Rust(x: (f32, f32)) -> (f32, f32) {
    x
}

// CHECK: void @pass_f64_pair_Rust(ptr {{.*}}%{{[^ ]+}}, ptr {{.*}}%{{[^ ]+}})
#[no_mangle]
fn pass_f64_pair_Rust(x: (f64, f64)) -> (f64, f64) {
    x
}

// CHECK-LABEL: define{{.*}} i64 @pass_f32_u32_Rust(i64
#[no_mangle]
fn pass_f32_u32_Rust(x: (f32, u32)) -> (f32, u32) {
    x
}

// CHECK-LABEL: define{{.*}} void @pass_f64_u64_Rust(ptr
// CHECK-SAME: sret([16 x i8]){{.*}} %{{[^,]+}}, ptr
#[no_mangle]
fn pass_f64_u64_Rust(x: (f64, u64)) -> (f64, u64) {
    x
}

// CHECK-LABEL: define{{.*}} { i32, i32 } @pass_u32_pair_Rust(i32{{[^,]*}}, i32
#[no_mangle]
fn pass_u32_pair_Rust(x: (u32, u32)) -> (u32, u32) {
    x
}

#[repr(transparent)]
pub struct WrappedPair((f32, u32));

// CHECK-LABEL: define{{.*}} i64 @pass_wrapped_pair_Rust(i64
#[no_mangle]
fn pass_wrapped_pair_Rust(x: WrappedPair) -> WrappedPair {
    x
}

#[repr(C)]
pub struct RecordPair((f32, u32));

// CHECK-LABEL: define{{.*}} i64 @pass_record_pair_Rust(i64
#[no_mangle]
fn pass_record_pair_Rust(x: RecordPair) -> RecordPair {
    x
}

pub enum MaybeFloat {
    None,
    Some(bool, f32),
}

// CHECK-LABEL: define{{.*}} i64 @pass_maybe_float_Rust(i64
#[no_mangle]
fn pass_maybe_float_Rust(x: MaybeFloat) -> MaybeFloat {
    x
}

pub struct ScalarWrapper(f64);

// CHECK-LABEL: define{{.*}} i64 @pass_scalar_wrapper_Rust(i64
#[no_mangle]
fn pass_scalar_wrapper_Rust(x: ScalarWrapper) -> ScalarWrapper {
    x
}

#[repr(u32)]
pub enum TaggedFloat {
    None,
    Some(f32),
}

// CHECK-LABEL: define{{.*}} i64 @pass_tagged_float_Rust(i64
#[no_mangle]
fn pass_tagged_float_Rust(x: TaggedFloat) -> TaggedFloat {
    x
}
