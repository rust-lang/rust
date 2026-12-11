// Test that codegen treats calls to a naked function as if they might unwind, even if the body of
// the naked function definitely does not unwind.

//@ needs-unwind
//@ needs-asm-support
//@ compile-flags: -O -Cno-prepopulate-passes -Cpanic=unwind

#![crate_type = "lib"]

struct Boom;

impl Drop for Boom {
    #[inline(never)]
    fn drop(&mut self) {}
}

#[no_mangle]
pub fn caller() {
    // CHECK-LABEL: @caller(
    // CHECK: invoke void @callee(
    // CHECK-NOT: call void @callee(
    let boom = Boom;
    callee();
    core::mem::forget(boom);
}

#[unsafe(naked)]
#[no_mangle]
pub extern "C-unwind" fn callee() {
    core::arch::naked_asm!("")
}
