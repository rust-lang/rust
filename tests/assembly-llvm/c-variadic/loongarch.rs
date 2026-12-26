//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: LOONGARCH32 LOONGARCH64
//@ [LOONGARCH32] compile-flags: -Copt-level=3 --target loongarch32-unknown-none
//@ [LOONGARCH32] needs-llvm-components: loongarch
//@ [LOONGARCH64] compile-flags: -Copt-level=3 --target loongarch64-unknown-linux-gnu
//@ [LOONGARCH64] needs-llvm-components: loongarch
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
    // LOONGARCH32: ld.w $a1, $a0, 0
    // LOONGARCH32-NEXT: addi.w $a1, $a1, 7
    // LOONGARCH32-NEXT: addi.w $a2, $zero, -8
    // LOONGARCH32-NEXT: and $a1, $a1, $a2
    // LOONGARCH32-NEXT: fld.d $fa0, $a1, 0
    // LOONGARCH32-NEXT: addi.w $a1, $a1, 8
    // LOONGARCH32-NEXT: st.w $a1, $a0, 0
    // LOONGARCH32-NEXT: ret
    //
    // LOONGARCH64: ld.d $a1, $a0, 0
    // LOONGARCH64-NEXT: fld.d $fa0, $a1, 0
    // LOONGARCH64-NEXT: addi.d $a1, $a1, 8
    // LOONGARCH64-NEXT: st.d $a1, $a0, 0
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // LOONGARCH32: ld.w $a2, $a0, 0
    // LOONGARCH32-NEXT: ld.w $a1, $a2, 0
    // LOONGARCH32-NEXT: addi.w $a2, $a2, 4
    // LOONGARCH32-NEXT: st.w $a2, $a0, 0
    // LOONGARCH32-NEXT: move $a0, $a1
    // LOONGARCH32-NEXT: ret
    //
    // LOONGARCH64: ld.d $a2, $a0, 0
    // LOONGARCH64-NEXT: ld.w $a1, $a2, 0
    // LOONGARCH64-NEXT: addi.d $a2, $a2, 8
    // LOONGARCH64-NEXT: st.d $a2, $a0, 0
    // LOONGARCH64-NEXT: move $a0, $a1
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // LOONGARCH32: ld.w $a1, $a0, 0
    // LOONGARCH32-NEXT: addi.w $a1, $a1, 7
    // LOONGARCH32-NEXT: addi.w $a2, $zero, -8
    // LOONGARCH32-NEXT: and $a3, $a1, $a2
    // LOONGARCH32-NEXT: ld.w $a2, $a3, 0
    // LOONGARCH32-NEXT: ld.w $a1, $a3, 4
    // LOONGARCH32-NEXT: addi.w $a3, $a3, 8
    // LOONGARCH32-NEXT: st.w $a3, $a0, 0
    // LOONGARCH32-NEXT: move $a0, $a2
    // LOONGARCH32-NEXT: ret
    //
    // LOONGARCH64: ld.d $a2, $a0, 0
    // LOONGARCH64-NEXT: ld.d $a1, $a2, 0
    // LOONGARCH64-NEXT: addi.d $a2, $a2, 8
    // LOONGARCH64-NEXT: st.d $a2, $a0, 0
    // LOONGARCH64-NEXT: move $a0, $a1
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_pointer_width = "64")]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // LOONGARCH64-LABEL: read_i128
    //
    // LOONGARCH64: ld.d $a1, $a0, 0
    // LOONGARCH64-NEXT: addi.d $a1, $a1, 15
    // LOONGARCH64-NEXT: move $a3, $a1
    // LOONGARCH64-NEXT: bstrins.d $a3, $zero, 3, 0
    // LOONGARCH64-NEXT: ori $a2, $zero, 8
    // LOONGARCH64-NEXT: bstrins.d $a1, $a2, 3, 0
    // LOONGARCH64-NEXT: ld.d $a1, $a1, 0
    // LOONGARCH64-NEXT: ld.d $a2, $a3, 0
    // LOONGARCH64-NEXT: addi.d $a3, $a3, 16
    // LOONGARCH64-NEXT: st.d $a3, $a0, 0
    // LOONGARCH64-NEXT: move $a0, $a2
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // CHECK-LABEL: read_complex_f32
    //
    // LOONGARCH32: ld.w $a1, $a0, 0
    // LOONGARCH32-NEXT: fld.s $fa0, $a1, 0
    // LOONGARCH32-NEXT: fld.s $fa1, $a1, 4
    // LOONGARCH32-NEXT: addi.w $a1, $a1, 8
    // LOONGARCH32-NEXT: st.w $a1, $a0, 0
    // LOONGARCH32-NEXT: ret
    //
    // LOONGARCH64: ld.d $a1, $a0, 0
    // LOONGARCH64-NEXT: fld.s $fa0, $a1, 0
    // LOONGARCH64-NEXT: fld.s $fa1, $a1, 4
    // LOONGARCH64-NEXT: addi.d $a1, $a1, 8
    // LOONGARCH64-NEXT: st.d $a1, $a0, 0
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // CHECK-LABEL: read_complex_f64
    //
    // LOONGARCH32: ld.w $a1, $a0, 0
    // LOONGARCH32-NEXT: ld.w $a2, $a1, 0
    // LOONGARCH32-NEXT: fld.d $fa0, $a2, 0
    // LOONGARCH32-NEXT: fld.d $fa1, $a2, 8
    // LOONGARCH32-NEXT: addi.w $a1, $a1, 4
    // LOONGARCH32-NEXT: st.w $a1, $a0, 0
    // LOONGARCH32-NEXT: ret
    //
    // LOONGARCH64: ld.d $a1, $a0, 0
    // LOONGARCH64-NEXT: fld.d $fa0, $a1, 0
    // LOONGARCH64-NEXT: fld.d $fa1, $a1, 8
    // LOONGARCH64-NEXT: addi.d $a1, $a1, 16
    // LOONGARCH64-NEXT: st.d $a1, $a0, 0
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f128(ap: &mut VaList<'_>) -> Complex<f128> {
    // CHECK-LABEL: read_complex_f128
    //
    // LOONGARCH32: ld.w $a2, $a1, 0
    // LOONGARCH32-NEXT: ld.w $a3, $a2, 0
    // LOONGARCH32-NEXT: addi.w $a2, $a2, 4
    // LOONGARCH32-NEXT: st.w $a2, $a1, 0
    // LOONGARCH32-NEXT: ld.w $a1, $a3, 0
    // LOONGARCH32-NEXT: ld.w $a2, $a3, 4
    // LOONGARCH32-NEXT: ld.w $a4, $a3, 8
    // LOONGARCH32-NEXT: ld.w $a5, $a3, 12
    // LOONGARCH32-NEXT: st.w $a1, $a0, 0
    // LOONGARCH32-NEXT: st.w $a2, $a0, 4
    // LOONGARCH32-NEXT: st.w $a4, $a0, 8
    // LOONGARCH32-NEXT: st.w $a5, $a0, 12
    // LOONGARCH32-NEXT: ld.w $a1, $a3, 16
    // LOONGARCH32-NEXT: ld.w $a2, $a3, 20
    // LOONGARCH32-NEXT: ld.w $a4, $a3, 24
    // LOONGARCH32-NEXT: ld.w $a3, $a3, 28
    // LOONGARCH32-NEXT: st.w $a1, $a0, 16
    // LOONGARCH32-NEXT: st.w $a2, $a0, 20
    // LOONGARCH32-NEXT: st.w $a4, $a0, 24
    // LOONGARCH32-NEXT: st.w $a3, $a0, 28
    // LOONGARCH32-NEXT: ret
    //
    // LOONGARCH64: ld.d $a2, $a1, 0
    // LOONGARCH64-NEXT: ld.d $a3, $a2, 0
    // LOONGARCH64-NEXT: vld $vr0, $a3, 0
    // LOONGARCH64-NEXT: vld $vr1, $a3, 16
    // LOONGARCH64-NEXT: addi.d $a2, $a2, 8
    // LOONGARCH64-NEXT: st.d $a2, $a1, 0
    // LOONGARCH64-NEXT: vst $vr0, $a0, 0
    // LOONGARCH64-NEXT: vst $vr1, $a0, 16
    // LOONGARCH64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // LOONGARCH32: read_ptr = read_i32
    // LOONGARCH64: read_ptr = read_i64
    ap.next_arg()
}
