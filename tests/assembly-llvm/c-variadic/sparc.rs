//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: SPARC_LLVM23 SPARC_LLVM24 SPARC64
//@ [SPARC_LLVM23] max-llvm-major-version: 23
//@ [SPARC_LLVM23] compile-flags: --target sparc-unknown-linux-gnu
//@ [SPARC_LLVM23] needs-llvm-components: sparc
//@ [SPARC_LLVM23] filecheck-flags: --check-prefix SPARC
//@ [SPARC_LLVM24] min-llvm-version: 24
//@ [SPARC_LLVM24] compile-flags: --target sparc-unknown-linux-gnu
//@ [SPARC_LLVM24] needs-llvm-components: sparc
//@ [SPARC_LLVM24] filecheck-flags: --check-prefix SPARC
//@ [SPARC64] compile-flags: --target sparc64-unknown-linux-gnu
//@ [SPARC64] needs-llvm-components: sparc
//@ compile-flags: -Copt-level=3 -Crelocation-model=static -Cforce-unwind-tables=no
#![feature(no_core, lang_items, intrinsics, rustc_attrs, asm_experimental_arch, f128)]
#![cfg_attr(target_arch = "sparc", feature(c_variadic_experimental_arch))]
#![no_core]
#![crate_type = "lib"]

// Check that the assembly that rustc generates matches what clang emits.

extern crate minicore;
use minicore::ffi::VaList;
use minicore::num::Complex;
use minicore::*;

unsafe extern "C" {
    safe fn sink(_: i32, _: ...);
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f32(c: &Complex<f32>) {
    // CHECK-LABEL: pass_complex_f32
    //
    // SPARC: save %sp, -104, %sp
    // SPARC-NEXT: ld [%i0], %f0
    // SPARC-NEXT: ld [%i0+4], %f1
    // SPARC-NEXT: st %f0, [%fp+-8]
    // SPARC-NEXT: st %f1, [%fp+-4]
    // SPARC-NEXT: mov 42, %o1
    // SPARC-NEXT: add %fp, -8, %o2
    // SPARC-NEXT: call sink
    // SPARC-NEXT: mov %g0, %o0
    // SPARC-NEXT: ret
    // SPARC-NEXT: restore
    //
    // SPARC64: ld [%o0], %o1
    // SPARC64-NEXT: ld [%o0+4], %o0
    // SPARC64-NEXT: sllx %o1, 32, %o1
    // SPARC64-NEXT: or %o1, %o0, %o2
    // SPARC64-NEXT: mov 42, %o1
    // SPARC64-NEXT: mov %g0, %o0
    // SPARC64-NEXT: mov %o7, %g1
    // SPARC64-NEXT: call sink
    // SPARC64-NEXT: mov %g1, %o7
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f64(c: &Complex<f64>) {
    // CHECK-LABEL: pass_complex_f64
    //
    // SPARC: save %sp, -112, %sp
    // SPARC-NEXT: ldd [%i0], %f0
    // SPARC-NEXT: ldd [%i0+8], %f2
    // SPARC-NEXT: std %f0, [%fp+-16]
    // SPARC-NEXT: std %f2, [%fp+-8]
    // SPARC-NEXT: mov 42, %o1
    // SPARC-NEXT: add %fp, -16, %o2
    // SPARC-NEXT: call sink
    // SPARC-NEXT: mov %g0, %o0
    // SPARC-NEXT: ret
    // SPARC-NEXT: restore
    //
    // SPARC64: ldx [%o0], %o2
    // SPARC64-NEXT: ldx [%o0+8], %o3
    // SPARC64-NEXT: mov 42, %o1
    // SPARC64-NEXT: mov %g0, %o0
    // SPARC64-NEXT: mov %o7, %g1
    // SPARC64-NEXT: call sink
    // SPARC64-NEXT: mov %g1, %o7
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f128(c: &Complex<f128>) {
    // CHECK-LABEL: pass_complex_f128
    //
    // SPARC: save %sp, -128, %sp
    // SPARC-NEXT: ldd [%i0+8], [[FREG0:%f[0-9]+]]
    // SPARC-NEXT: ldd [%i0], [[FREG2:%f[0-9]+]]
    // SPARC-NEXT: ldd [%i0+24], [[FREG4:%f[0-9]+]]
    // SPARC-NEXT: ldd [%i0+16], [[FREG6:%f[0-9]+]]
    // SPARC-NEXT: std [[FREG0]], [%fp+-24]
    // SPARC-NEXT: std [[FREG2]], [%fp+-32]
    // SPARC-NEXT: std [[FREG4]], [%fp+-8]
    // SPARC-NEXT: std [[FREG6]], [%fp+-16]
    // SPARC-NEXT: mov 42, %o1
    // SPARC-NEXT: add %fp, -32, %o2
    // SPARC-NEXT: call sink
    // SPARC-NEXT: mov %g0, %o0
    // SPARC-NEXT: ret
    // SPARC-NEXT: restore
    //
    // SPARC64: save %sp, -208, %sp
    // SPARC64-NEXT: ldd [%i0], [[FREG0:%f[0-9]+]]
    // SPARC64-NEXT: ldd [%i0+8], [[FREG2:%f[0-9]+]]
    // SPARC64-NEXT: ldd [%i0+16], [[FREG4:%f[0-9]+]]
    // SPARC64-NEXT: ldd [%i0+24], [[FREG6:%f[0-9]+]]
    // SPARC64-NEXT: add %fp, 2015, %o2
    // SPARC64-NEXT: or %o2, 8, %i0
    // SPARC64-NEXT: std [[FREG2]], [%i0]
    // SPARC64-NEXT: std [[FREG0]], [%fp+2015]
    // SPARC64-NEXT: std [[FREG6]], [%fp+2039]
    // SPARC64-NEXT: std [[FREG4]], [%fp+2031]
    // SPARC64-NEXT: mov 42, %o1
    // SPARC64-NEXT: call sink
    // SPARC64-NEXT: mov %g0, %o0
    // SPARC64-NEXT: ret
    // SPARC64-NEXT: restore
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 8, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC-NEXT: ld [%o1+4], %o0
    // SPARC-NEXT: add %sp, 96, %o2
    // SPARC-NEXT: or %o2, 4, %o2
    // SPARC-NEXT: st %o0, [%o2]
    // SPARC-NEXT: ld [%o1], %o0
    // SPARC-NEXT: st %o0, [%sp+96]
    // SPARC-NEXT: ldd [%sp+96], %f0
    // SPARC-NEXT: retl
    // SPARC-NEXT: add %sp, 104, %sp
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 8, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldd [%o1], %f0
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f128(ap: &mut VaList<'_>) -> f128 {
    // CHECK-LABEL: read_f128
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 4, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC-NEXT: ld [%o1], %o1
    // SPARC-NEXT: ld [%sp+64], %o0
    // SPARC-NEXT: ldd [%o1+8], %o2
    // SPARC-NEXT: std %o2, [%o0+8]
    // SPARC-NEXT: ldd [%o1], %o2
    // SPARC-NEXT: jmp %o7+12
    // SPARC-NEXT: std %o2, [%o0]
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 15, %o1
    // SPARC64-NEXT: and %o1, -16, %o1
    // SPARC64-NEXT: add %o1, 16, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: ldd [%o1], %f0
    // SPARC64-NEXT: or %o1, 8, %o0
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldd [%o0], %f2
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // CHECK-LABEL: read_complex_f32
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 4, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC-NEXT: ld [%o1], %o0
    // SPARC-NEXT: ld [%o0], %f0
    // SPARC-NEXT: retl
    // SPARC-NEXT: ld [%o0+4], %f1
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 8, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: ld [%o1], %f0
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ld [%o1+4], %f1
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // CHECK-LABEL: read_complex_f64
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 4, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC-NEXT: ld [%o1], %o0
    // SPARC-NEXT: ldd [%o0], %f0
    // SPARC-NEXT: retl
    // SPARC-NEXT: ldd [%o0+8], %f2
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 16, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: ldd [%o1], %f0
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldd [%o1+8], %f2
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f128(ap: &mut VaList<'_>) -> Complex<f128> {
    // CHECK-LABEL: read_complex_f128
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 4, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC-NEXT: ld [%o1], %o0
    // SPARC-NEXT: ldd [%o0], %f0
    // SPARC-NEXT: ldd [%o0+8], %f2
    // SPARC-NEXT: ldd [%o0+16], %f4
    // SPARC-NEXT: retl
    // SPARC-NEXT: ldd [%o0+24], %f6
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 8, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: ldx [%o1], %o0
    // SPARC64-NEXT: ldd [%o0], %f0
    // SPARC64-NEXT: ldd [%o0+8], %f2
    // SPARC64-NEXT: ldd [%o0+16], %f4
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldd [%o0+24], %f6
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 4, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC-NEXT: retl
    // SPARC-NEXT: ld [%o1], %o0
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 8, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldsw [%o1+4], %o0
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // SPARC: ld [%o0], %o1
    // SPARC-NEXT: add %o1, 8, %o2
    // SPARC-NEXT: st %o2, [%o0]
    // SPARC_LLVM23-NEXT: ld [%o1+4], %o0
    // SPARC_LLVM23-NEXT: add %sp, 96, %o2
    // SPARC_LLVM23-NEXT: or %o2, 4, %o2
    // SPARC_LLVM23-NEXT: st %o0, [%o2]
    // SPARC_LLVM23-NEXT: ld [%o1], %o0
    // SPARC_LLVM23-NEXT: st %o0, [%sp+96]
    // SPARC_LLVM23-NEXT: ldd [%sp+96], %o0
    // SPARC_LLVM23-NEXT: retl
    // SPARC_LLVM23-NEXT: add %sp, 104, %sp
    //
    // SPARC_LLVM24-NEXT: ld [%o1], %o0
    // SPARC_LLVM24-NEXT: retl
    // SPARC_LLVM24-NEXT: ld [%o1+4], %o1
    //
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 8, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldx [%o1], %o0
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_pointer_width = "64")]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // SPARC64-LABEL: read_i128
    // SPARC64: ldx [%o0], %o1
    // SPARC64-NEXT: add %o1, 15, %o1
    // SPARC64-NEXT: and %o1, -16, %o1
    // SPARC64-NEXT: add %o1, 16, %o2
    // SPARC64-NEXT: stx %o2, [%o0]
    // SPARC64-NEXT: ldx [%o1], %o0
    // SPARC64-NEXT: or %o1, 8, %o1
    // SPARC64-NEXT: retl
    // SPARC64-NEXT: ldx [%o1], %o1
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // SPARC: read_ptr = read_i32
    // SPARC64: read_ptr = read_i64
    ap.next_arg()
}
