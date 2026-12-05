// Since we have a local that needs to be dropped, we would normally lower helper call as an LLVM
// invoke. This test checks that (when optimizations are enabled) we realize that the body of the
// helper cannot actually unwind, and emit an LLVM call instead of an invoke.

//@ compile-flags: -O -C no-prepopulate-passes

#![crate_type = "lib"]

#[no_mangle]
pub fn outer(a: u8) -> u8 {
    let _p = Pow;
    helper(a)
    // CHECK-LABEL: @outer(
    // CHECK: call noundef i8 @{{.*}}helper(i8 noundef
}

#[inline(never)]
fn helper(a: u8) -> u8 {
    a + 1
}

struct Pow;

impl Drop for Pow {
    fn drop(&mut self) {
        panic!("pow!");
    }
}
