//@ add-minicore
//@ assembly-output: emit-asm
//
//@ compile-flags: -Copt-level=3 --target s390x-unknown-linux-gnu -Ctarget-cpu=z10
//@ needs-llvm-components: systemz
#![feature(no_core, lang_items, intrinsics, rustc_attrs)]
#![no_core]
#![crate_type = "lib"]

// Check that the assembly that rustc generates matches what clang emits.

extern crate minicore;
use minicore::ffi::VaList;
use minicore::*;

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64:
    // CHECK: lg [[REG1:%r[0-9]+]], 8(%r2)
    // CHECK-NEXT: clgijh [[REG1]], 3, .LBB0_2
    // CHECK-NEXT: lg [[REG2:%r[0-9]+]], 24(%r2)
    // CHECK-NEXT: sllg %r4, [[REG1]], 3
    // CHECK-NEXT: la [[REG2]], 128(%r4,[[REG2]])
    // CHECK-NEXT: la %r0, 1([[REG1]])
    // CHECK-NEXT: stg %r0, 8(%r2)
    // CHECK-NEXT: ld %f0, 0([[REG2]])
    // CHECK-NEXT: br %r14
    // CHECK-NEXT: .LBB0_2:
    // CHECK-NEXT: lg [[REG3:%r[0-9]+]], 16(%r2)
    // CHECK-NEXT: la %r0, 8([[REG3]])
    // CHECK-NEXT: stg %r0, 16(%r2)
    // CHECK-NEXT: ld %f0, 0([[REG3]])
    // CHECK-NEXT: br %r14
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32:
    // CHECK: lg [[REG1:%r[0-9]+]], 0(%r2)
    // CHECK-NEXT: clgijh [[REG1]], 4, .LBB1_2
    // CHECK-NEXT: lg [[REG2:%r[0-9]+]], 24(%r2)
    // CHECK-NEXT: sllg %r4, [[REG1]], 3
    // CHECK-NEXT: la [[REG2]], 20(%r4,[[REG2]])
    // CHECK-NEXT: la %r0, 1([[REG1]])
    // CHECK-NEXT: stg %r0, 0(%r2)
    // CHECK-NEXT: lgf %r2, 0([[REG2]])
    // CHECK-NEXT: br %r14
    // CHECK-NEXT: .LBB1_2:
    // CHECK-NEXT: lg [[REG3:%r[0-9]+]], 16(%r2)
    // CHECK-NEXT: la [[REG4:%r[0-9]+]], 4([[REG3]])
    // CHECK-NEXT: la %r0, 8([[REG3]])
    // CHECK-NEXT: stg %r0, 16(%r2)
    // CHECK-NEXT: lgf %r2, 0([[REG4]])
    // CHECK-NEXT: br %r14
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64:
    // CHECK: lg [[REG1:%r[0-9]+]], 0(%r2)
    // CHECK-NEXT: clgijh [[REG1]], 4, .LBB2_2
    // CHECK-NEXT: lg [[REG2:%r[0-9]+]], 24(%r2)
    // CHECK-NEXT: sllg %r4, [[REG1]], 3
    // CHECK-NEXT: la [[REG2]], 16(%r4,[[REG2]])
    // CHECK-NEXT: la %r0, 1([[REG1]])
    // CHECK-NEXT: stg %r0, 0(%r2)
    // CHECK-NEXT: lg %r2, 0([[REG2]])
    // CHECK-NEXT: br %r14
    // CHECK-NEXT: .LBB2_2:
    // CHECK-NEXT: lg [[REG3:%r[0-9]+]], 16(%r2)
    // CHECK-NEXT: la %r0, 8([[REG3]])
    // CHECK-NEXT: stg %r0, 16(%r2)
    // CHECK-NEXT: lg %r2, 0([[REG3]])
    // CHECK-NEXT: br %r14
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // CHECK-LABEL: read_i128:
    // CHECK: lg [[REG1:%r[0-9]+]], 0(%r3)
    // CHECK-NEXT: clgijh [[REG1]], 4, .LBB3_2
    // CHECK-NEXT: lg [[REG2:%r[0-9]+]], 24(%r3)
    // CHECK-NEXT: sllg %r5, [[REG1]], 3
    // CHECK-NEXT: la [[REG2]], 16(%r5,[[REG2]])
    // CHECK-NEXT: la %r0, 1([[REG1]])
    // CHECK-NEXT: stg %r0, 0(%r3)
    // CHECK-NEXT: lg %r1, 0([[REG2]])
    // CHECK-NEXT: mvc 0(16,%r2), 0(%r1)
    // CHECK-NEXT: br %r14
    // CHECK-NEXT: .LBB3_2:
    // CHECK-NEXT: lg [[REG3:%r[0-9]+]], 16(%r3)
    // CHECK-NEXT: la %r0, 8([[REG3]])
    // CHECK-NEXT: stg %r0, 16(%r3)
    // CHECK-NEXT: lg %r1, 0([[REG3]])
    // CHECK-NEXT: mvc 0(16,%r2), 0(%r1)
    // CHECK-NEXT: br %r14
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // CHECK: read_ptr = read_i64
    ap.next_arg()
}
