//@ edition: 2024
//@ compile-flags: -Copt-level=3 -Zmerge-functions=disabled
//@ only-64bit
//
// Check that Vec slice conversions preserve the length range assumption.

#![crate_type = "lib"]

// CHECK-LABEL: @vec_as_slice_len
#[unsafe(no_mangle)]
pub fn vec_as_slice_len(v: &Vec<u8>) -> usize {
    // CHECK: %[[LEN:.+]] = load i64
    // CHECK-NEXT: %[[IN_RANGE:.+]] = icmp sgt i64 %[[LEN]], -1
    // CHECK-NEXT: call void @llvm.assume(i1 %[[IN_RANGE]])
    // CHECK-NEXT: ret i64 %[[LEN]]
    v.as_slice().len()
}

// CHECK-LABEL: @vec_as_slice_mut_len
#[unsafe(no_mangle)]
pub fn vec_as_slice_mut_len(v: &mut Vec<u8>) -> usize {
    // CHECK: %[[MUT_LEN:.+]] = load i64
    // CHECK-NEXT: %[[MUT_IN_RANGE:.+]] = icmp sgt i64 %[[MUT_LEN]], -1
    // CHECK-NEXT: call void @llvm.assume(i1 %[[MUT_IN_RANGE]])
    // CHECK-NEXT: ret i64 %[[MUT_LEN]]
    v.as_mut_slice().len()
}
