// Compiler:
//
// Run-time:
//   status: 0

#![feature(core_intrinsics)]
#![allow(internal_features)]

use std::hint::black_box;
use std::intrinsics::compare_bytes;

// Use a fixed-width signed type so libgccjit sees the distinct integer type.
#[cfg(target_pointer_width = "64")]
type Length = i64;
#[cfg(target_pointer_width = "32")]
type Length = i32;
#[cfg(target_pointer_width = "16")]
type Length = i16;

#[inline(never)]
fn compare(a: &[u8], b: &[u8], len: Length) -> i32 {
    // A transmute can leave the length with a signed GCC type at the memcmp call.
    let len = unsafe { std::mem::transmute::<Length, usize>(len) };
    assert!(len <= a.len() && len <= b.len());
    unsafe { compare_bytes(a.as_ptr(), b.as_ptr(), len) }
}

fn main() {
    let a = black_box(b"abc".as_slice());
    let b = black_box(b"abd".as_slice());
    assert_eq!(compare(a, b, black_box(0)), 0);
    assert_eq!(compare(a, b, black_box(2)), 0);
    assert!(compare(a, b, black_box(3)) < 0);
    assert!(compare(b, a, black_box(3)) > 0);
}
