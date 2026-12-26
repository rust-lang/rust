//@ compile-flags: -Copt-level=3
//@ edition:2021
#![crate_type = "lib"]

//! Tests to verify slice len range assumptions when slice len is loaded from
//! memory. These tests avoid slice parameters directly because those lower to
//! ptr, len pairs with a range attribute on the len.

// CHECK-LABEL: @as_slice_len_out_of_range(
#[no_mangle]
pub fn as_slice_len_out_of_range(v: &Vec<u8>) -> bool {
    // CHECK-NEXT: start:
    // CHECK-NEXT: ret i1 false
    // CHECK-NEXT: }
    v.as_slice().len() > isize::MAX as usize
}

pub struct Utf16View<'a> {
    pub units: &'a [u16],
}

// CHECK-LABEL: @signed_byte_size(
#[no_mangle]
pub fn signed_byte_size(view: &Utf16View<'_>) -> isize {
    // CHECK-NOT: br i1
    // CHECK-NOT: unwrap_failed
    // CHECK: %[[BYTES:.+]] = shl {{.*}}, 1{{(,|$)}}
    let bytes = view.units.len().checked_mul(2).unwrap();
    // CHECK-NEXT: ret {{.*}} %[[BYTES]]
    // CHECK-NEXT: }
    isize::try_from(bytes).unwrap()
}
