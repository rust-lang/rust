// Since we have a local that needs to be dropped, we would normally lower the call as an LLVM
// invoke. This test checks that (when optimizations are enabled) we realize that the body of the
// callee cannot actually unwind, and emit an LLVM call instead of an invoke.
//
// This test also checks that the optimization does *not* apply when the callee has weak linkage or
// when the callee is an EII.

//@ compile-flags: -O -C no-prepopulate-passes
//@ needs-unwind

#![crate_type = "lib"]
#![feature(linkage)]
#![feature(extern_item_impls, extern_item_default_impls)]
#![feature(explicit_tail_calls)]
#![allow(incomplete_features)]

struct Pow;

impl Drop for Pow {
    #[inline(never)]
    fn drop(&mut self) {}
}

#[no_mangle]
pub fn outer_inferrable(a: u8) -> u8 {
    // CHECK-LABEL: @outer_inferrable(
    // CHECK: call noundef i8 @{{.*}}inferrable(
    // CHECK-NOT: invoke noundef i8 @{{.*}}inferrable(
    let p = Pow;
    let r = inferrable(a);
    core::mem::forget(p);
    r
}

#[inline(never)]
fn inferrable(a: u8) -> u8 {
    a + 1
}

#[no_mangle]
pub fn outer_weak_linkage(a: u8) -> u8 {
    // CHECK-LABEL: @outer_weak_linkage(
    // CHECK: invoke noundef i8 @{{.*}}weak(
    // CHECK-NOT: call noundef i8 @{{.*}}weak(
    let p = Pow;
    let r = weak(a);
    core::mem::forget(p);
    r
}

#[linkage = "weak"]
#[inline(never)]
fn weak(a: u8) -> u8 {
    a + 1
}

#[no_mangle]
pub fn outer_eii(a: u8) -> u8 {
    // We need a more precise check here to dodge the shim function
    // that the EII implementation adds.
    // CHECK-LABEL: @outer_eii(
    // CHECK: invoke noundef i8 @{{.*}}nounwind_inferred10eii_helper(
    // CHECK-NOT: call noundef i8 @{{.*}}nounwind_inferred10eii_helper(
    let p = Pow;
    let r = eii_helper(a);
    core::mem::forget(p);
    r
}

#[eii]
fn eii_helper(a: u8) -> u8 {
    a + 1
}

#[no_mangle]
pub fn tail_calls(a: u8) -> u8 {
    // CHECK-LABEL: @tail_calls(
    // CHECK: invoke noundef i8 @{{.*}}tail_caller(
    // CHECK-NOT: call noundef i8 @{{.*}}tail_caller(
    let p = Pow;
    let r = tail_caller(a);
    core::mem::forget(p);
    r
}

#[inline(never)]
fn tail_caller(a: u8) -> u8 {
    #[inline(never)]
    fn inner(a: u8) -> u8 {
        a + 1
    }

    become inner(a)
}
