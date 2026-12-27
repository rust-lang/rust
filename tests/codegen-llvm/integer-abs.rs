//@ compile-flags: -C opt-level=3 -C no-prepopulate-passes

// This is intentionally testing what we emit, not what LLVM optimises it to.
// (MIR optimizations are on to remove the standard library wrappers.)

#![crate_type = "lib"]

// CHECK-LABEL: i32 @i32_abs(i32 noundef %x)
#[no_mangle]
pub fn i32_abs(x: i32) -> u32 {
    // CHECK: start:
    // CHECK: [[RETP:%.+]] = alloca [4 x i8]
    // CHECK: icmp slt i32 %x, 0
    // CHECK: store i32 {{.+}}, ptr [[RETP]]
    // CHECK: store i32 {{.+}}, ptr [[RETP]]
    // CHECK: [[RET:%.+]] = load i32, ptr [[RETP]]
    // CHECK: ret i32 [[RET]]
    x.unsigned_abs()
}
