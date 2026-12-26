//! Regression test for <https://github.com/rust-lang/rust/issues/39827>.
//! This test ensures that volatile intrinsics can be specialised with
//! zero-sized types and, in case of copy/set functions, can accept
//! number of elements equal to zero.

//@ run-pass
#![feature(core_intrinsics)]

use std::intrinsics::{volatile_load, volatile_set_memory, volatile_store};

fn main() {
    let mut dst_pair = (1, 2);
    let mut dst_empty = ();
    let src_empty = ();

    const COUNT_0: usize = 0;
    const COUNT_100: usize = 100;

    unsafe {
        volatile_set_memory(&mut dst_empty, 0, COUNT_100);
        volatile_set_memory(&mut dst_pair, 0, COUNT_0);
        volatile_store(&mut dst_empty, ());
        volatile_store(&mut dst_empty, src_empty);
        volatile_load(&src_empty);
    }
}
