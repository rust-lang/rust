//@ run-pass
#![feature(core_intrinsics)]
#![feature(const_heap)]

use std::intrinsics;

fn main() {
    const {
        unsafe {
            let ptr1 = intrinsics::const_allocate(0, 1);
            let ptr2 = intrinsics::const_allocate(0, 1);
            intrinsics::const_deallocate(ptr1, 0, 1);
            intrinsics::const_deallocate(ptr2, 0, 1);
        }
    }
}
