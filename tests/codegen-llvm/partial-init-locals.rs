//@ compile-flags: -Copt-level=3

#![crate_type = "lib"]
#![feature(partial_init_locals)]

// Check LLVM IR drops only initialized drop fields without drop flags.

unsafe extern "C" {
    fn mark_left();
    fn mark_right();
}

struct DropLeft;
struct DropRight;

impl Drop for DropLeft {
    fn drop(&mut self) {
        unsafe {
            mark_left();
        }
    }
}

impl Drop for DropRight {
    fn drop(&mut self) {
        unsafe {
            mark_right();
        }
    }
}

// CHECK-LABEL: @drop_only_initialized_left
// CHECK-NOT: br i1
// CHECK-NOT: mark_right
// CHECK: {{(tail )?}}call void @mark_left()
// CHECK-NOT: br i1
// CHECK-NOT: mark_right
// CHECK: ret void
#[no_mangle]
pub fn drop_only_initialized_left(flag: bool) {
    let mut tuple: (DropLeft, DropRight, u32);
    tuple.0 = DropLeft;
    if flag {
        tuple.2 = 1;
    }
}
