//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: ARMV7_HF ARM_SF
//@ [ARMV7_HF] compile-flags: -Copt-level=3 --target armv7-unknown-linux-gnueabihf
//@ [ARMV7_HF] needs-llvm-components: arm
//@ [ARM_SF] compile-flags: -Copt-level=3 --target arm-unknown-linux-gnueabi
//@ [ARM_SF] needs-llvm-components: arm
#![feature(no_core, lang_items, intrinsics, rustc_attrs)]
#![no_core]
#![crate_type = "lib"]

extern crate minicore;
use minicore::ffi::VaList;
use minicore::num::Complex;
use minicore::*;

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64
    //
    // ARMV7_HF: ldr r1, [r0]
    // ARMV7_HF-NEXT: add r1, r1, #7
    // ARMV7_HF-NEXT: bic r1, r1, #7
    // ARMV7_HF-NEXT: vldmia r1!, {d0}
    // ARMV7_HF-NEXT: str r1, [r0]
    // ARMV7_HF-NEXT: bx lr
    //
    // ARM_SF: ldr r1, [r0]
    // ARM_SF-NEXT: add r1, r1, #7
    // ARM_SF-NEXT: bic r1, r1, #7
    // ARM_SF-NEXT: mov r3, r1
    // ARM_SF-NEXT: ldr r1, [r1, #4]
    // ARM_SF-NEXT: ldr r2, [r3], #8
    // ARM_SF-NEXT: str r3, [r0]
    // ARM_SF-NEXT: mov r0, r2
    // ARM_SF-NEXT: bx lr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // ARMV7_HF: ldr r2, [r0]
    // ARMV7_HF-NEXT: ldr r1, [r2], #4
    // ARMV7_HF-NEXT: str r2, [r0]
    // ARMV7_HF-NEXT: mov r0, r1
    // ARMV7_HF-NEXT: bx lr
    //
    // ARM_SF: ldr r2, [r0]
    // ARM_SF-NEXT: ldr r1, [r2], #4
    // ARM_SF-NEXT: str r2, [r0]
    // ARM_SF-NEXT: mov r0, r1
    // ARM_SF-NEXT: bx lr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // ARMV7_HF: ldr r1, [r0]
    // ARMV7_HF-NEXT: add r1, r1, #7
    // ARMV7_HF-NEXT: bic r3, r1, #7
    // ARMV7_HF-NEXT: ldr r1, [r3, #4]
    // ARMV7_HF-NEXT: ldr r2, [r3], #8
    // ARMV7_HF-NEXT: str r3, [r0]
    // ARMV7_HF-NEXT: mov r0, r2
    // ARMV7_HF-NEXT: bx lr
    //
    // ARM_SF: ldr r1, [r0]
    // ARM_SF-NEXT: add r1, r1, #7
    // ARM_SF-NEXT: bic r1, r1, #7
    // ARM_SF-NEXT: mov r3, r1
    // ARM_SF-NEXT: ldr r1, [r1, #4]
    // ARM_SF-NEXT: ldr r2, [r3], #8
    // ARM_SF-NEXT: str r3, [r0]
    // ARM_SF-NEXT: mov r0, r2
    // ARM_SF-NEXT: bx lr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // CHECK-LABEL: read_complex_f32
    //
    // ARMV7_HF: ldr r1, [r0]
    // ARMV7_HF-NEXT: vldmia r1!, {s0, s1}
    // ARMV7_HF-NEXT: str r1, [r0]
    // ARMV7_HF-NEXT: bx lr
    //
    // ARM_SF: ldr r2, [r1]
    // ARM_SF-NEXT: ldm r2, {r3, r12}
    // ARM_SF-NEXT: stm r0, {r3, r12}
    // ARM_SF-NEXT: add r0, r2, #8
    // ARM_SF-NEXT: str r0, [r1]
    // ARM_SF-NEXT: bx lr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // CHECK-LABEL: read_complex_f64
    //
    // ARMV7_HF: ldr r1, [r0]
    // ARMV7_HF-NEXT: add r1, r1, #7
    // ARMV7_HF-NEXT: bic r1, r1, #7
    // ARMV7_HF-NEXT: vldmia r1!, {d0, d1}
    // ARMV7_HF-NEXT: str r1, [r0]
    // ARMV7_HF-NEXT: bx lr
    //
    // ARM_SF: ldr r2, [r1]
    // ARM_SF-NEXT: add r2, r2, #7
    // ARM_SF-NEXT: bic r2, r2, #7
    // ARM_SF-NEXT: add r3, r2, #16
    // ARM_SF-NEXT: str r3, [r1]
    // ARM_SF-NEXT: ldm r2, {r1, r3, r12}
    // ARM_SF-NEXT: ldr r2, [r2, #12]
    // ARM_SF-NEXT: stm r0, {r1, r3, r12}
    // ARM_SF-NEXT: str r2, [r0, #12]
    // ARM_SF-NEXT: bx lr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // CHECK: read_ptr = read_i32
    ap.next_arg()
}
