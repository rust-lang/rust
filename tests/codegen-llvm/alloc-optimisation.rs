//@ compile-flags: -Copt-level=3 -Zmerge-functions=disabled
#![feature(maybe_uninit_fill)]
#![crate_type = "lib"]

use std::mem::MaybeUninit;

// An allocation can be elided when it's never used.
#[no_mangle]
pub fn alloc_test(data: u32) {
    // CHECK-LABEL: @alloc_test
    // CHECK-NEXT: start:
    // CHECK-NEXT: ; call __rustc::__rust_no_alloc_shim_is_unstable_v2
    // CHECK-NEXT: tail call void @_R{{.+}}__rust_no_alloc_shim_is_unstable_v2()
    // CHECK-NEXT: ret void
    let x = Box::new(data);
    drop(x);
}

// The cases below optimize a fresh allocation into __rust_alloc_zeroed, instead of
// performing a normal __rust_alloc and then a memset to zero the memory. The end result
// is the same but __rust_alloc_zeroed (similarly to calloc in C) is likely more efficient.
//
// This optimization is not guaranteed, but it is useful and we should not regress it by accident.

#[inline]
fn write_filled<T: Clone>(mut b: Box<[MaybeUninit<T>]>, v: T) -> Box<[T]> {
    <[MaybeUninit<T>]>::write_filled(&mut *b, v);
    unsafe { b.assume_init() }
}

#[no_mangle]
pub fn write_filled_u8(n: usize) -> Box<[u8]> {
    // CHECK-LABEL: @write_filled_u8
    // CHECK-NOT: call {{.*}}__rust_alloc(
    // CHECK: call {{.*}}__rust_alloc_zeroed(
    // CHECK-NOT: call {{.*}}__rust_alloc(
    write_filled(Box::new_uninit_slice(n), 0)
}

#[no_mangle]
pub fn write_filled_u16(n: usize) -> Box<[u16]> {
    // CHECK-LABEL: @write_filled_u16
    // CHECK-NOT: call {{.*}}__rust_alloc(
    // CHECK: call {{.*}}__rust_alloc_zeroed(
    // CHECK-NOT: call {{.*}}__rust_alloc(
    write_filled(Box::new_uninit_slice(n), 0)
}

#[no_mangle]
pub fn write_filled_u64(n: usize) -> Box<[u64]> {
    // CHECK-LABEL: @write_filled_u64
    // CHECK-NOT: call {{.*}}__rust_alloc(
    // CHECK: call {{.*}}__rust_alloc_zeroed(
    // CHECK-NOT: call {{.*}}__rust_alloc(
    write_filled(Box::new_uninit_slice(n), 0)
}

#[no_mangle]
pub fn write_filled_none(n: usize) -> Box<[Option<&'static u8>]> {
    // CHECK-LABEL: @write_filled_none
    // CHECK-NOT: call {{.*}}__rust_alloc(
    // CHECK: call {{.*}}__rust_alloc_zeroed(
    // CHECK-NOT: call {{.*}}__rust_alloc(
    write_filled(Box::new_uninit_slice(n), None)
}
