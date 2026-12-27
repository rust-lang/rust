//@ compile-flags: -C opt-level=3 -C no-prepopulate-passes

// This is intentionally testing what we emit, not what LLVM optimises it to.
// (MIR optimizations are on to remove the standard library wrappers.)

#![crate_type = "lib"]

// CHECK-LABEL: i32 @i32_abs(i32 noundef %x)
#[no_mangle]
pub fn i32_abs(x: i32) -> u32 {
    // CHECK: start:
    // CHECK-NEXT: %[[RET:.+]] = call i32 @llvm.abs.i32(i32 %x, i1 false)
    // CHECK-NEXT: ret i32 %[[RET]]
    x.unsigned_abs()
}
