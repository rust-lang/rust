//@ assembly-output: emit-asm
//@ revisions: opt0 opt1 opt2 opt3
//@[opt0] compile-flags: -Copt-level=0
//@[opt1] compile-flags: -Copt-level=1
//@[opt2] compile-flags: -Copt-level=2
//@[opt3] compile-flags: -Copt-level=3
//@ filecheck-flags: --implicit-check-not=__atomic_compare_exchange_16
//@ only-x86_64
#![crate_type = "cdylib"]

// Test that `cmpxchg16b` always expands to `lock cmpxchg16b` and never to a libcall.

use std::arch::x86_64::cmpxchg16b;
use std::hint::black_box;
use std::sync::atomic::Ordering::SeqCst;

#[unsafe(no_mangle)]
fn foo() {
    let mut wide = 0u128;
    if is_x86_feature_detected!("cmpxchg16b") {
        black_box(unsafe { cmpxchg16b(&mut wide, 7, 9, SeqCst, SeqCst) });
    }
}

// The instruction is emitted in `std::arch::x86_64::cmpxchg16b`, which we can't easily CHECK-LABEL.
// The `implicit-check-not` already checks that the libcall is never emitted, so we can just check
// that the instruction is emitted somewhere.
//
// CHECK: lock cmpxchg16b
