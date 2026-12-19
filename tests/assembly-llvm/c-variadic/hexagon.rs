//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: HEXAGON_MUSL HEXAGON_NONE
//@ [HEXAGON_MUSL] compile-flags: -Copt-level=3 --target hexagon-unknown-linux-musl
//@ [HEXAGON_NONE] compile-flags: -Copt-level=3 --target hexagon-unknown-none-elf
//@ needs-llvm-components: hexagon
#![feature(no_core, lang_items, intrinsics, rustc_attrs)]
#![no_core]
#![crate_type = "lib"]

extern crate minicore;
use minicore::ffi::VaList;
use minicore::*;

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // HEXAGON_MUSL: {
    // HEXAGON_MUSL-NEXT: r1 = r0
    // HEXAGON_MUSL-NEXT: r0 = memw(r0+#0)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = add(r0,#3)
    // HEXAGON_MUSL-NEXT: r3 = memw(r1+#4)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = and(r0,#-4)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r2 = add(r0,#4)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: p0 = cmp.gtu(r2,r3)
    // HEXAGON_MUSL-NEXT: if (!p0.new) jumpr:nt r31
    // HEXAGON_MUSL-NEXT: if (!p0.new) r0 = memw(r0+#0)
    // HEXAGON_MUSL-NEXT: if (!p0.new) memw(r1+#0) = r2
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: .LBB0_1:
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = memw(r1+#8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = add(r0,#3)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = and(r0,#-4)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r2 = add(r0,#4)
    // HEXAGON_MUSL-NEXT: r0 = memw(r0+#0)
    // HEXAGON_MUSL-NEXT: memw(r1+#8) = r2.new
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: jumpr r31
    // HEXAGON_MUSL-NEXT: memw(r1+#0) = r2
    // HEXAGON_MUSL-NEXT: }
    //
    // HEXAGON_NONE: {
    // HEXAGON_NONE-NEXT: r2 = memw(r0+#0)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1 = memw(r2++#4)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: jumpr r31
    // HEXAGON_NONE-NEXT: r0 = r1
    // HEXAGON_NONE-NEXT: memw(r0+#0) = r2
    // HEXAGON_NONE-NEXT: }
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // HEXAGON_MUSL: {
    // HEXAGON_MUSL-NEXT: r2 = r0
    // HEXAGON_MUSL-NEXT: r0 = memw(r0+#0)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = add(r0,#7)
    // HEXAGON_MUSL-NEXT: r1 = memw(r2+#4)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = and(r0,#-8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r3 = add(r0,#8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: p0 = cmp.gtu(r3,r1)
    // HEXAGON_MUSL-NEXT: if (!p0.new) jumpr:nt r31
    // HEXAGON_MUSL-NEXT: if (!p0.new) r1:0 = memd(r0+#0)
    // HEXAGON_MUSL-NEXT: if (!p0.new) memw(r2+#0) = r3
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: .LBB1_1:
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = memw(r2+#8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = add(r0,#7)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = and(r0,#-8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r3 = add(r0,#8)
    // HEXAGON_MUSL-NEXT: r1:0 = memd(r0+#0)
    // HEXAGON_MUSL-NEXT: memw(r2+#8) = r3.new
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: jumpr r31
    // HEXAGON_MUSL-NEXT: memw(r2+#0) = r3
    // HEXAGON_MUSL-NEXT: }
    //
    // HEXAGON_NONE: {
    // HEXAGON_NONE-NEXT: r1 = memw(r0+#0)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1 = add(r1,#7)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1 = and(r1,#-8)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r3:2 = memd(r1++#8)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1:0 = combine(r3,r2)
    // HEXAGON_NONE-NEXT: jumpr r31
    // HEXAGON_NONE-NEXT: memw(r0+#0) = r1
    // HEXAGON_NONE-NEXT: }
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64
    //
    // HEXAGON_MUSL: {
    // HEXAGON_MUSL-NEXT: r2 = r0
    // HEXAGON_MUSL-NEXT: r0 = memw(r0+#0)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = add(r0,#7)
    // HEXAGON_MUSL-NEXT: r1 = memw(r2+#4)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = and(r0,#-8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r3 = add(r0,#8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: p0 = cmp.gtu(r3,r1)
    // HEXAGON_MUSL-NEXT: if (!p0.new) jumpr:nt r31
    // HEXAGON_MUSL-NEXT: if (!p0.new) r1:0 = memd(r0+#0)
    // HEXAGON_MUSL-NEXT: if (!p0.new) memw(r2+#0) = r3
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: .LBB2_1:
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = memw(r2+#8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = add(r0,#7)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r0 = and(r0,#-8)
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: r3 = add(r0,#8)
    // HEXAGON_MUSL-NEXT: r1:0 = memd(r0+#0)
    // HEXAGON_MUSL-NEXT: memw(r2+#8) = r3.new
    // HEXAGON_MUSL-NEXT: }
    // HEXAGON_MUSL-NEXT: {
    // HEXAGON_MUSL-NEXT: jumpr r31
    // HEXAGON_MUSL-NEXT: memw(r2+#0) = r3
    // HEXAGON_MUSL-NEXT: }
    //
    // HEXAGON_NONE: {
    // HEXAGON_NONE-NEXT: r1 = memw(r0+#0)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1 = add(r1,#7)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1 = and(r1,#-8)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r3:2 = memd(r1++#8)
    // HEXAGON_NONE-NEXT: }
    // HEXAGON_NONE-NEXT: {
    // HEXAGON_NONE-NEXT: r1:0 = combine(r3,r2)
    // HEXAGON_NONE-NEXT: jumpr r31
    // HEXAGON_NONE-NEXT: memw(r0+#0) = r1
    // HEXAGON_NONE-NEXT: }
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // CHECK-LABEL: read_ptr
    // CHECK: .set read_ptr, read_i32
    ap.next_arg()
}
