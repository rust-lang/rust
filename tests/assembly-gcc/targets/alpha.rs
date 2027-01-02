//@ only-alpha
//@ revisions: alpha_unknown_linux_gnu
//@ assembly-output: emit-asm
//@ compile-flags: -Copt-level=2

#![no_std]
#![crate_type = "lib"]

// CHECK-LABEL: alpha_add:
// CHECK: addq
#[no_mangle]
pub extern "C" fn alpha_add(a: u64, b: u64) -> u64 {
    a.wrapping_add(b)
}

// CHECK-LABEL: alpha_add_f32:
// CHECK: adds/su
#[no_mangle]
pub extern "C" fn alpha_add_f32(a: f32, b: f32) -> f32 {
    a + b
}

// CHECK-LABEL: alpha_add_f64:
// CHECK: addt/su
#[no_mangle]
pub extern "C" fn alpha_add_f64(a: f64, b: f64) -> f64 {
    a + b
}
