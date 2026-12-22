// related: #58645
//@compile-flags: -Zmiri-tree-borrows
#![feature(core_intrinsics)]
use std::intrinsics::{volatile_load, volatile_set_memory, volatile_store};

fn main() {
    unsafe {
        let i: &mut (i32, i32) = &mut (0, 0);
        volatile_store(i, (1, 2));
        assert_eq!(volatile_load(i), (1, 2));
        assert_eq!(i, &mut (1, 2));
        volatile_set_memory(&raw mut i.0, 1u8, 2);
        assert_eq!(*i, (0x01010101, 0x01010101));
    }
}
