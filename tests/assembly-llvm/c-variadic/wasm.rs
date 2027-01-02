//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: WASM32 WASM64
//@ [WASM32] compile-flags: -Copt-level=3 -Zmerge-functions=disabled --target wasm32-unknown-unknown
//@ [WASM32] needs-llvm-components: webassembly
//@ [WASM64] compile-flags: -Copt-level=3 -Zmerge-functions=disabled --target wasm64-unknown-unknown
//@ [WASM64] needs-llvm-components: webassembly
#![feature(no_core, lang_items, intrinsics, rustc_attrs, f128)]
#![no_core]
#![crate_type = "lib"]

// Check that the assembly that rustc generates matches what clang emits.

extern crate minicore;
use minicore::ffi::VaList;
use minicore::num::Complex;
use minicore::*;

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // WASM32-LABEL: read_f64:
    // WASM32: local.get 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: i32.const 7
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.const -8
    // WASM32-NEXT: i32.and
    // WASM32-NEXT: local.tee 1
    // WASM32-NEXT: i32.const 8
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: f64.load 0
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_f64:
    // WASM64: local.get 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 7
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -8
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 1
    // WASM64-NEXT: i64.const 8
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: f64.load 0
    // WASM64-NEXT: end_function
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // WASM32-LABEL: read_i32:
    // WASM32: local.get 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 1
    // WASM32-NEXT: i32.const 4
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_i32:
    // WASM64: local.get 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: local.tee 1
    // WASM64-NEXT: i64.const 4
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i32.load 0
    // WASM64-NEXT: end_function
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // WASM32-LABEL: read_ptr:
    // WASM32: local.get 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 1
    // WASM32-NEXT: i32.const 4
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_ptr:
    // WASM64: local.get 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 7
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -8
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 1
    // WASM64-NEXT: i64.const 8
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: end_function
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // WASM32-LABEL: read_i64:
    // WASM32: local.get 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: i32.const 7
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.const -8
    // WASM32-NEXT: i32.and
    // WASM32-NEXT: local.tee 1
    // WASM32-NEXT: i32.const 8
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i64.load 0
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_i64:
    // WASM64: local.get 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 7
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -8
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 1
    // WASM64-NEXT: i64.const 8
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: end_function
    ap.next_arg()
}

// Clang and Rustc use a different ABI for i128 on wasm32, and LLVM optimizes differently if we use
// a mutable reference instead of just a pointer. With this setup we match the equivalent Clang
// input exactly.
#[unsafe(no_mangle)]
unsafe extern "C" fn read_i128(out: *mut i128, ap: *mut VaList<'_>) {
    // WASM32-LABEL: read_i128:
    // WASM32: local.get 1
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: i32.const 15
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.const -16
    // WASM32-NEXT: i32.and
    // WASM32-NEXT: local.tee 2
    // WASM32-NEXT: i32.const 16
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 2
    // WASM32-NEXT: i64.load 0
    // WASM32-NEXT: i64.store 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 2
    // WASM32-NEXT: i64.load 8
    // WASM32-NEXT: i64.store 8
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_i128:
    // WASM64: local.get 1
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 15
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -16
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 2
    // WASM64-NEXT: i64.const 16
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 2
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 2
    // WASM64-NEXT: i64.load 8
    // WASM64-NEXT: i64.store 8
    // WASM64-NEXT: end_function
    let ap = &mut *ap;
    *out = ap.next_arg();
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(out: *mut Complex<f32>, ap: *mut VaList<'_>) {
    // WASM32-LABEL: read_complex_f32:
    // WASM32: local.get 1
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 2
    // WASM32-NEXT: i32.const 4
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 2
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: i64.load 0:p2align=2
    // WASM32-NEXT: i64.store 0:p2align=2
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_complex_f32:
    // WASM64: local.get 1
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 7
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -8
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 2
    // WASM64-NEXT: i64.const 8
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 2
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.load 0:p2align=2
    // WASM64-NEXT: i64.store 0:p2align=2
    // WASM64-NEXT: end_function
    let ap = &mut *ap;
    *out = ap.next_arg();
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(out: *mut Complex<f64>, ap: *mut VaList<'_>) {
    // WASM32-LABEL: read_complex_f64:
    // WASM32: local.get 1
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 2
    // WASM32-NEXT: i32.const 4
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 2
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 1
    // WASM32-NEXT: f64.load 0
    // WASM32-NEXT: local.set 3
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: f64.load 8
    // WASM32-NEXT: f64.store 8
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 3
    // WASM32-NEXT: f64.store 0
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_complex_f64:
    // WASM64: local.get 1
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 7
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -8
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 2
    // WASM64-NEXT: i64.const 8
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 2
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: local.tee 1
    // WASM64-NEXT: f64.load 0
    // WASM64-NEXT: local.set 3
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: f64.load 8
    // WASM64-NEXT: f64.store 8
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 3
    // WASM64-NEXT: f64.store 0
    // WASM64-NEXT: end_function
    let ap = &mut *ap;
    *out = ap.next_arg();
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f128(out: *mut Complex<f128>, ap: *mut VaList<'_>) {
    // WASM32-LABEL: read_complex_f128:
    // WASM32: local.get 1
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 2
    // WASM32-NEXT: i32.const 4
    // WASM32-NEXT: i32.add
    // WASM32-NEXT: i32.store 0
    // WASM32-NEXT: local.get 2
    // WASM32-NEXT: i32.load 0
    // WASM32-NEXT: local.tee 1
    // WASM32-NEXT: i64.load 0
    // WASM32-NEXT: local.set 3
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i64.load 16
    // WASM32-NEXT: i64.store 16
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i64.load 8
    // WASM32-NEXT: local.set 4
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 1
    // WASM32-NEXT: i64.load 24
    // WASM32-NEXT: i64.store 24
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 3
    // WASM32-NEXT: i64.store 0
    // WASM32-NEXT: local.get 0
    // WASM32-NEXT: local.get 4
    // WASM32-NEXT: i64.store 8
    // WASM32-NEXT: end_function
    //
    // WASM64-LABEL: read_complex_f128:
    // WASM64: local.get 1
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: i64.const 7
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.const -8
    // WASM64-NEXT: i64.and
    // WASM64-NEXT: local.tee 2
    // WASM64-NEXT: i64.const 8
    // WASM64-NEXT: i64.add
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 2
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: local.tee 1
    // WASM64-NEXT: i64.load 0
    // WASM64-NEXT: local.set 2
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 16
    // WASM64-NEXT: i64.store 16
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 8
    // WASM64-NEXT: local.set 3
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 1
    // WASM64-NEXT: i64.load 24
    // WASM64-NEXT: i64.store 24
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 2
    // WASM64-NEXT: i64.store 0
    // WASM64-NEXT: local.get 0
    // WASM64-NEXT: local.get 3
    // WASM64-NEXT: i64.store 8
    // WASM64-NEXT: end_function
    let ap = &mut *ap;
    *out = ap.next_arg();
}
