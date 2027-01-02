//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: RISCV32 RISCV64
//@ [RISCV32] compile-flags: -Copt-level=3 --target riscv32gc-unknown-linux-gnu
//@ [RISCV32] needs-llvm-components: riscv
//@ [RISCV64] compile-flags: -Copt-level=3 --target riscv64gc-unknown-linux-gnu
//@ [RISCV64] needs-llvm-components: riscv
#![feature(no_core, lang_items, intrinsics, rustc_attrs, f128)]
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
    // RISCV32: lw a1, 0(a0)
    // RISCV32-NEXT: addi a1, a1, 7
    // RISCV32-NEXT: andi a1, a1, -8
    // RISCV32-NEXT: fld fa0, 0(a1)
    // RISCV32-NEXT: addi a1, a1, 8
    // RISCV32-NEXT: sw a1, 0(a0)
    // RISCV32-NEXT: ret
    //
    // RISCV64: ld a1, 0(a0)
    // RISCV64-NEXT: fld fa0, 0(a1)
    // RISCV64-NEXT: addi a1, a1, 8
    // RISCV64-NEXT: sd a1, 0(a0)
    // RISCV64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // RISCV32: lw a2, 0(a0)
    // RISCV32-NEXT: lw [[VAL:a[0-1]]], 0(a2)
    // RISCV32-NEXT: addi a2, a2, 4
    // RISCV32-NEXT: sw a2, 0([[PTR:a[0-1]]])
    // RISCV32: ret
    //
    // RISCV64: ld a2, 0(a0)
    // RISCV64-NEXT: lw [[VAL:a[0-1]]], 0(a2)
    // RISCV64-NEXT: addi a2, a2, 8
    // RISCV64-NEXT: sd a2, 0([[PTR:a[0-1]]])
    // RISCV64: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // RISCV32: lw [[PTR:a[0-1]]], 0(a0)
    // RISCV32-NEXT: addi [[PTR]], [[PTR]], 7
    // RISCV32-NEXT: andi a3, [[PTR]], -8
    // RISCV32-NEXT: lw [[LOW:a[02]]], 0(a3)
    // RISCV32-NEXT: lw a1, 4(a3)
    // RISCV32-NEXT: addi a3, a3, 8
    // RISCV32-NEXT: sw a3, 0([[LIST:a[02]]])
    // RISCV32: ret
    //
    // RISCV64: ld a2, 0(a0)
    // RISCV64-NEXT: ld [[VAL:a[0-1]]], 0(a2)
    // RISCV64-NEXT: addi a2, a2, 8
    // RISCV64-NEXT: sd a2, 0([[PTR:a[0-1]]])
    // RISCV64: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_pointer_width = "64")]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // RISCV64-LABEL: read_i128
    //
    // RISCV64: ld [[PTR:a[0-1]]], 0(a0)
    // RISCV64-NEXT: addi [[PTR]], [[PTR]], 15
    // RISCV64-NEXT: andi a3, [[PTR]], -16
    // RISCV64-NEXT: ld [[LOW:a[02]]], 0(a3)
    // RISCV64-NEXT: ld a1, 8(a3)
    // RISCV64-NEXT: addi a3, a3, 16
    // RISCV64-NEXT: sd a3, 0([[LIST:a[02]]])
    // RISCV64: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // CHECK-LABEL: read_complex_f32
    //
    // RISCV32: lw a1, 0(a0)
    // RISCV32-NEXT: flw fa0, 0(a1)
    // RISCV32-NEXT: flw fa1, 4(a1)
    // RISCV32-NEXT: addi a1, a1, 8
    // RISCV32-NEXT: sw a1, 0(a0)
    // RISCV32-NEXT: ret
    //
    // RISCV64: ld a1, 0(a0)
    // RISCV64-NEXT: flw fa0, 0(a1)
    // RISCV64-NEXT: flw fa1, 4(a1)
    // RISCV64-NEXT: addi a1, a1, 8
    // RISCV64-NEXT: sd a1, 0(a0)
    // RISCV64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // CHECK-LABEL: read_complex_f64
    //
    // RISCV32: lw a1, 0(a0)
    // RISCV32-NEXT: lw a2, 0(a1)
    // RISCV32-NEXT: fld fa0, 0(a2)
    // RISCV32-NEXT: fld fa1, 8(a2)
    // RISCV32-NEXT: addi a1, a1, 4
    // RISCV32-NEXT: sw a1, 0(a0)
    // RISCV32-NEXT: ret
    //
    // RISCV64: ld a1, 0(a0)
    // RISCV64-NEXT: fld fa0, 0(a1)
    // RISCV64-NEXT: fld fa1, 8(a1)
    // RISCV64-NEXT: addi a1, a1, 16
    // RISCV64-NEXT: sd a1, 0(a0)
    // RISCV64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f128(ap: &mut VaList<'_>) -> Complex<f128> {
    // CHECK-LABEL: read_complex_f128
    //
    // RISCV32: lw a2, 0(a1)
    // RISCV32-NEXT: lw a3, 0(a2)
    // RISCV32-NEXT: addi a2, a2, 4
    // RISCV32-NEXT: sw a2, 0(a1)
    // RISCV32-NEXT: lw a1, 0(a3)
    // RISCV32-NEXT: lw a2, 4(a3)
    // RISCV32-NEXT: lw a4, 8(a3)
    // RISCV32-NEXT: lw a5, 12(a3)
    // RISCV32-DAG: lw [[W4:[at][0-9]]], 16(a3)
    // RISCV32-DAG: lw [[W5:[at][0-9]]], 20(a3)
    // RISCV32-DAG: lw [[W6:[at][0-9]]], 24(a3)
    // RISCV32-DAG: lw a3, 28(a3)
    // RISCV32-DAG: sw a1, 0(a0)
    // RISCV32-DAG: sw a2, 4(a0)
    // RISCV32-DAG: sw a4, 8(a0)
    // RISCV32-DAG: sw a5, 12(a0)
    // RISCV32-NEXT: sw [[W4]], 16(a0)
    // RISCV32-NEXT: sw [[W5]], 20(a0)
    // RISCV32-NEXT: sw [[W6]], 24(a0)
    // RISCV32-NEXT: sw a3, 28(a0)
    // RISCV32-NEXT: ret
    //
    // RISCV64: ld a2, 0(a1)
    // RISCV64-NEXT: ld a3, 0(a2)
    // RISCV64-DAG: ld [[D0:a[0-9]]], 0(a3)
    // RISCV64-DAG: ld [[D1:a[0-9]]], 8(a3)
    // RISCV64-DAG: ld [[D2:a[0-9]]], 16(a3)
    // RISCV64-DAG: ld a3, 24(a3)
    // RISCV64-DAG: addi a2, a2, 8
    // RISCV64-DAG: sd a2, 0(a1)
    // RISCV64-NEXT: sd [[D0]], 0(a0)
    // RISCV64-NEXT: sd [[D1]], 8(a0)
    // RISCV64-NEXT: sd [[D2]], 16(a0)
    // RISCV64-NEXT: sd a3, 24(a0)
    // RISCV64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // RISCV32: read_ptr = read_i32
    // RISCV64: read_ptr = read_i64
    ap.next_arg()
}
