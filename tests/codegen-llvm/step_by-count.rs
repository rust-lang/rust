//@ compile-flags: -Copt-level=3

#![crate_type = "lib"]

// `count` on a `StepBy` over a slice iterator is computed from the length, without iterating.

// CHECK-LABEL: @slice_step_by_count
#[no_mangle]
pub fn slice_step_by_count(s: &[u32]) -> usize {
    // CHECK-NOT: br {{.*}}
    // CHECK-NOT: call
    // CHECK: ret
    s.iter().step_by(2).count()
}
