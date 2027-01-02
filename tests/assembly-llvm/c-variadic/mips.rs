//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: MIPS MIPS64 MIPS64EL
//@ needs-llvm-components: mips
//@ [MIPS] compile-flags: --target mips-unknown-linux-gnu
//@ [MIPS64] compile-flags: --target mipsisa64r6-unknown-linux-gnuabi64
//@ [MIPS64EL] compile-flags: --target mips64el-unknown-linux-gnuabi64
//@ compile-flags: -Copt-level=3 -Crelocation-model=static -Cforce-unwind-tables=no
#![feature(no_core, lang_items, intrinsics, rustc_attrs, asm_experimental_arch, f128)]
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
    // MIPS: addiu $sp, $sp, -24
    // MIPS-NEXT: sw $ra, 20($sp)
    // MIPS-NEXT: lw $7, 4($4)
    // MIPS-NEXT: lw $6, 0($4)
    // MIPS-NEXT: addiu $4, $zero, 0
    // MIPS-NEXT: jal sink
    // MIPS-NEXT: addiu $5, $zero, 42
    // MIPS-NEXT: lw $ra, 20($sp)
    // MIPS-NEXT: jr $ra
    // MIPS-NEXT: addiu $sp, $sp, 24
    //
    // MIPS64: daddiu $sp, $sp, -16
    // MIPS64-NEXT: sd $ra, 8($sp)
    // MIPS64-NEXT: ld $6, 0($4)
    // MIPS64-DAG:  daddiu $4, $zero, 0
    // MIPS64-DAG:  daddiu $5, $zero, 42
    // MIPS64-DAG:  {{jal|balc}} sink
    // MIPS64-NEXT: ld $ra, 8($sp)
    // MIPS64-NEXT: jr $ra
    // MIPS64-NEXT: daddiu $sp, $sp, 16
    //
    // MIPS64EL: daddiu $sp, $sp, -16
    // MIPS64EL-NEXT: sd $ra, 8($sp)
    // MIPS64EL-NEXT: ldl $6, 7($4)
    // MIPS64EL-NEXT: daddiu $5, $zero, 42
    // MIPS64EL-NEXT: ldr $6, 0($4)
    // MIPS64EL-NEXT: jal sink
    // MIPS64EL-NEXT: daddiu $4, $zero, 0
    // MIPS64EL-NEXT: ld $ra, 8($sp)
    // MIPS64EL-NEXT: jr $ra
    // MIPS64EL-NEXT: daddiu $sp, $sp, 16
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f64(c: &Complex<f64>) {
    // CHECK-LABEL: pass_complex_f64
    //
    // MIPS: addiu $sp, $sp, -32
    // MIPS-NEXT: sw $ra, 28($sp)
    // MIPS-NEXT: lw $7, 4($4)
    // MIPS-NEXT: lw $6, 0($4)
    // MIPS-NEXT: lw $1, 8($4)
    // MIPS-NEXT: lw $2, 12($4)
    // MIPS-NEXT: addiu $4, $zero, 0
    // MIPS-NEXT: addiu $5, $zero, 42
    // MIPS-NEXT: sw $2, 20($sp)
    // MIPS-NEXT: jal sink
    // MIPS-NEXT: sw $1, 16($sp)
    // MIPS-NEXT: lw $ra, 28($sp)
    // MIPS-NEXT: jr $ra
    // MIPS-NEXT: addiu $sp, $sp, 32
    //
    // MIPS64: daddiu $sp, $sp, -16
    // MIPS64-NEXT: sd $ra, 8($sp)
    // MIPS64-NEXT: ld $7, 8($4)
    // MIPS64-NEXT: ld $6, 0($4)
    // MIPS64-DAG:  daddiu $4, $zero, 0
    // MIPS64-DAG:  daddiu $5, $zero, 42
    // MIPS64-DAG:  {{jal|balc}} sink
    // MIPS64-NEXT: ld $ra, 8($sp)
    // MIPS64-NEXT: jr $ra
    // MIPS64-NEXT: daddiu $sp, $sp, 16
    //
    // MIPS64EL: daddiu $sp, $sp, -16
    // MIPS64EL-NEXT: sd $ra, 8($sp)
    // MIPS64EL-NEXT: ld $7, 8($4)
    // MIPS64EL-NEXT: ld $6, 0($4)
    // MIPS64EL-NEXT: daddiu $4, $zero, 0
    // MIPS64EL-NEXT: jal sink
    // MIPS64EL-NEXT: daddiu $5, $zero, 42
    // MIPS64EL-NEXT: ld $ra, 8($sp)
    // MIPS64EL-NEXT: jr $ra
    // MIPS64EL-NEXT: daddiu $sp, $sp, 16
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
#[cfg(any(target_arch = "mips64", target_arch = "mips64r6"))]
extern "C" fn pass_complex_f128(c: &Complex<f128>) {
    // MIPS64-LABEL: pass_complex_f128
    // MIPS64EL-LABEL: pass_complex_f128
    //
    // MIPS64: daddiu $sp, $sp, -16
    // MIPS64-NEXT: sd $ra, 8($sp)
    // MIPS64-NEXT: ld $9, 24($4)
    // MIPS64-NEXT: ld $8, 16($4)
    // MIPS64-NEXT: ld $7, 8($4)
    // MIPS64-NEXT: ld $6, 0($4)
    // MIPS64-DAG:  daddiu $4, $zero, 0
    // MIPS64-DAG:  daddiu $5, $zero, 42
    // MIPS64-DAG:  {{jal|balc}} sink
    // MIPS64-NEXT: ld $ra, 8($sp)
    // MIPS64-NEXT: jr $ra
    // MIPS64-NEXT: daddiu $sp, $sp, 16
    //
    // MIPS64EL: daddiu $sp, $sp, -16
    // MIPS64EL-NEXT: sd $ra, 8($sp)
    // MIPS64EL-NEXT: ld $9, 24($4)
    // MIPS64EL-NEXT: ld $8, 16($4)
    // MIPS64EL-NEXT: ld $7, 8($4)
    // MIPS64EL-NEXT: ld $6, 0($4)
    // MIPS64EL-NEXT: daddiu $4, $zero, 0
    // MIPS64EL-NEXT: jal sink
    // MIPS64EL-NEXT: daddiu $5, $zero, 42
    // MIPS64EL-NEXT: ld $ra, 8($sp)
    // MIPS64EL-NEXT: jr $ra
    // MIPS64EL-NEXT: daddiu $sp, $sp, 16
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // CHECK-LABEL: read_complex_f32
    //
    // MIPS: lw $1, 0($4)
    // MIPS-NEXT: addiu $2, $1, 8
    // MIPS-NEXT: sw $2, 0($4)
    // MIPS-NEXT: lwc1 $f0, 0($1)
    // MIPS-NEXT: lwc1 $f2, 4($1)
    // MIPS-NEXT: jr $ra
    // MIPS-NEXT: nop
    //
    // MIPS64: ld $1, 0($4)
    // MIPS64-NEXT: daddiu $2, $1, 8
    // MIPS64-NEXT: sd $2, 0($4)
    // MIPS64-NEXT: lwc1 $f0, 0($1)
    // MIPS64-NEXT: lwc1 $f2, 4($1)
    // MIPS64-NEXT: jrc $ra
    //
    // MIPS64EL: ld $1, 0($4)
    // MIPS64EL-NEXT: daddiu $2, $1, 8
    // MIPS64EL-NEXT: sd $2, 0($4)
    // MIPS64EL-NEXT: lwc1 $f0, 0($1)
    // MIPS64EL-NEXT: lwc1 $f2, 4($1)
    // MIPS64EL-NEXT: jr $ra
    // MIPS64EL-NEXT: nop
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // CHECK-LABEL: read_complex_f64
    //
    // MIPS: lw $1, 0($4)
    // MIPS-NEXT: addiu $2, $zero, -8
    // MIPS-NEXT: addiu $1, $1, 7
    // MIPS-NEXT: and $1, $1, $2
    // MIPS-NEXT: addiu $2, $1, 16
    // MIPS-NEXT: sw $2, 0($4)
    // MIPS-NEXT: ldc1 $f0, 0($1)
    // MIPS-NEXT: ldc1 $f2, 8($1)
    // MIPS-NEXT: jr $ra
    // MIPS-NEXT: nop
    //
    // MIPS64: ld $1, 0($4)
    // MIPS64-NEXT: daddiu $2, $1, 16
    // MIPS64-NEXT: sd $2, 0($4)
    // MIPS64-NEXT: ldc1 $f0, 0($1)
    // MIPS64-NEXT: ldc1 $f2, 8($1)
    // MIPS64-NEXT: jrc $ra
    //
    // MIPS64EL: ld $1, 0($4)
    // MIPS64EL-NEXT: daddiu $2, $1, 16
    // MIPS64EL-NEXT: sd $2, 0($4)
    // MIPS64EL-NEXT: ldc1 $f0, 0($1)
    // MIPS64EL-NEXT: ldc1 $f2, 8($1)
    // MIPS64EL-NEXT: jr $ra
    // MIPS64EL-NEXT: nop
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(any(target_arch = "mips64", target_arch = "mips64r6"))]
unsafe extern "C" fn read_complex_f128(ap: &mut VaList<'_>) -> Complex<f128> {
    // MIPS64-LABEL: read_complex_f128
    // MIPS64EL-LABEL: read_complex_f128
    //
    // MIPS64: ld $1, 0($5)
    // MIPS64-NEXT: daddiu $2, $zero, -16
    // MIPS64-NEXT: daddiu $1, $1, 15
    // MIPS64-NEXT: and $2, $1, $2
    // MIPS64-NEXT: daddiu $3, $2, 32
    // MIPS64-NEXT: sd $3, 0($5)
    // MIPS64-NEXT: daddiu $3, $zero, 8
    // MIPS64-NEXT: ld $5, 24($2)
    // MIPS64-NEXT: sd $5, 24($4)
    // MIPS64-NEXT: ld $5, 16($2)
    // MIPS64-NEXT: sd $5, 16($4)
    // MIPS64-NEXT: dins $1, $3, 0, 4
    // MIPS64-NEXT: ld $1, 0($1)
    // MIPS64-NEXT: sd $1, 8($4)
    // MIPS64-NEXT: ld $1, 0($2)
    // MIPS64-NEXT: move $2, $4
    // MIPS64-NEXT: jr $ra
    // MIPS64-NEXT: sd $1, 0($4)
    //
    // MIPS64EL: ld $1, 0($5)
    // MIPS64EL-NEXT: daddiu $2, $zero, -16
    // MIPS64EL-NEXT: daddiu $1, $1, 15
    // MIPS64EL-NEXT: and $2, $1, $2
    // MIPS64EL-NEXT: daddiu $3, $2, 32
    // MIPS64EL-NEXT: sd $3, 0($5)
    // MIPS64EL-NEXT: daddiu $3, $zero, 8
    // MIPS64EL-NEXT: ld $5, 24($2)
    // MIPS64EL-NEXT: sd $5, 24($4)
    // MIPS64EL-NEXT: ld $5, 16($2)
    // MIPS64EL-NEXT: sd $5, 16($4)
    // MIPS64EL-NEXT: dins $1, $3, 0, 4
    // MIPS64EL-NEXT: ld $1, 0($1)
    // MIPS64EL-NEXT: sd $1, 8($4)
    // MIPS64EL-NEXT: ld $1, 0($2)
    // MIPS64EL-NEXT: move $2, $4
    // MIPS64EL-NEXT: jr $ra
    // MIPS64EL-NEXT: sd $1, 0($4)
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64
    //
    // MIPS: lw  $1, 0($4)
    // MIPS-NEXT: addiu   $2, $zero, -8
    // MIPS-NEXT: addiu   $1, $1, 7
    // MIPS-NEXT: and $1, $1, $2
    // MIPS-NEXT: addiu   $2, $1, 8
    // MIPS-NEXT: sw  $2, 0($4)
    // MIPS-NEXT: ldc1    $f0, 0($1)
    // MIPS-NEXT: jr  $ra
    // MIPS-NEXT: nop
    //
    // MIPS64: ld  $1, 0($4)
    // MIPS64-NEXT: daddiu  $2, $1, 8
    // MIPS64-NEXT: sd  $2, 0($4)
    // MIPS64-NEXT: ldc1    $f0, 0($1)
    // MIPS64-NEXT: jrc $ra
    //
    // MIPS64EL: ld  $1, 0($4)
    // MIPS64EL-NEXT: daddiu  $2, $1, 8
    // MIPS64EL-NEXT: sd  $2, 0($4)
    // MIPS64EL-NEXT: ldc1    $f0, 0($1)
    // MIPS64EL-NEXT: jr  $ra
    // MIPS64EL-NEXT: nop
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // MIPS: lw  $1, 0($4)
    // MIPS-NEXT: addiu   $2, $1, 4
    // MIPS-NEXT: sw  $2, 0($4)
    // MIPS-NEXT: lw  $2, 0($1)
    // MIPS-NEXT: jr  $ra
    // MIPS-NEXT: nop
    //
    // MIPS64: ld  $1, 0($4)
    // MIPS64-NEXT: daddiu  $2, $1, 8
    // MIPS64-NEXT: sd  $2, 0($4)
    // MIPS64-NEXT: lw  $2, 4($1)
    // MIPS64-NEXT: jrc $ra
    //
    // MIPS64EL: ld  $1, 0($4)
    // MIPS64EL-NEXT: daddiu  $2, $1, 8
    // MIPS64EL-NEXT: sd  $2, 0($4)
    // MIPS64EL-NEXT: lw  $2, 0($1)
    // MIPS64EL-NEXT: jr  $ra
    // MIPS64EL-NEXT: nop
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // MIPS: lw  $1, 0($4)
    // MIPS-NEXT: addiu   $2, $zero, -8
    // MIPS-NEXT: addiu   $1, $1, 7
    // MIPS-NEXT: and $2, $1, $2
    // MIPS-NEXT: addiu   $3, $2, 8
    // MIPS-NEXT: sw  $3, 0($4)
    // MIPS-NEXT: addiu   $3, $zero, 4
    // MIPS-NEXT: lw  $2, 0($2)
    // MIPS-NEXT: ins $1, $3, 0, 3
    // MIPS-NEXT: lw  $3, 0($1)
    // MIPS-NEXT: jr  $ra
    // MIPS-NEXT: nop
    //
    // MIPS64: ld  $1, 0($4)
    // MIPS64-NEXT: daddiu  $2, $1, 8
    // MIPS64-NEXT: sd  $2, 0($4)
    // MIPS64-NEXT: ld  $2, 0($1)
    // MIPS64-NEXT: jrc $ra
    //
    // MIPS64EL: ld  $1, 0($4)
    // MIPS64EL-NEXT: daddiu  $2, $1, 8
    // MIPS64EL-NEXT: sd  $2, 0($4)
    // MIPS64EL-NEXT: ld  $2, 0($1)
    // MIPS64EL-NEXT: jr  $ra
    // MIPS64EL-NEXT: nop
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // MIPS: read_ptr = read_i32
    // MIPS64: read_ptr = read_i64
    // MIPS64EL: read_ptr = read_i64
    ap.next_arg()
}
