//@ compile-flags: -Copt-level=3

#![crate_type = "lib"]

// `Vec::remove` optimizes out the panic path if index is already bounds checked

// CHECK-LABEL: @vec_remove_manual_bound_check_no_panic
#[no_mangle]
pub fn vec_remove_manual_bound_check_no_panic(v: &mut Vec<Vec<u8>>, idx: usize) {
    // CHECK-NOT: call {{.*}}remove
    // CHECK-NOT: assert_failed
    if idx < v.len() {
        v.remove(idx);
    }
}

// CHECK-LABEL: @vec_remove_implied_bound_check_no_panic
#[no_mangle]
pub fn vec_remove_implied_bound_check_no_panic(v: &mut Vec<String>, s: &str) {
    // CHECK-NOT: call {{.*}}remove
    // CHECK-NOT: assert_failed
    if let Some(idx) = v.iter().position(|string| string == s) {
        v.remove(idx);
    }
}

// make sure that panicking really emits "assert_failed" somewhere in the IR
// CHECK-LABEL: @emit_failed_assert
#[no_mangle]
pub fn emit_failed_assert(v: &mut Vec<Vec<u16>>) {
    // CHECK: assert_failed
    v.remove(v.len());
}
