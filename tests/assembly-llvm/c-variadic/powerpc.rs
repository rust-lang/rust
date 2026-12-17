//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: POWERPC SPE POWERPC64 POWERPC64LE AIX
//@ [POWERPC] compile-flags: -Copt-level=3 --target powerpc-unknown-linux-gnu
//@ [POWERPC] needs-llvm-components: powerpc
//@ [POWERPC] filecheck-flags: --check-prefix PPC32
//@ [SPE] compile-flags: -Copt-level=3 --target powerpc-unknown-linux-gnuspe
//@ [SPE] needs-llvm-components: powerpc
//@ [SPE] filecheck-flags: --check-prefix PPC32
//@ [POWERPC64] compile-flags: -Copt-level=3 --target powerpc64-unknown-linux-gnu
//@ [POWERPC64] needs-llvm-components: powerpc
//@ [POWERPC64LE] compile-flags: -Copt-level=3 --target powerpc64le-unknown-linux-gnu
//@ [POWERPC64LE] needs-llvm-components: powerpc
//@ [AIX] compile-flags: -Copt-level=3 --target powerpc64-ibm-aix
//@ [AIX] needs-llvm-components: powerpc
#![feature(no_core, lang_items, intrinsics, rustc_attrs, f16, f128)]
#![no_core]
#![crate_type = "lib"]

// Check that the assembly that rustc generates matches what clang emits.

extern crate minicore;
#[cfg(target_arch = "powerpc")]
use minicore::arch::powerpc::ppcf128;
#[cfg(target_arch = "powerpc64")]
use minicore::arch::powerpc64::ppcf128;
use minicore::ffi::VaList;
use minicore::num::Complex;
use minicore::*;

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64
    //
    // POWERPC: lbz [[REG1:[0-9]+]], 1(3)
    // POWERPC-NEXT: cmplwi [[REG1]], 7
    // POWERPC-NEXT: bgt 0, .LBB0_2
    // POWERPC-NEXT: lwz [[REG2:[0-9]+]], 8(3)
    // POWERPC-NEXT: rlwinm 6, [[REG1]], 3, 24, 28
    // POWERPC-NEXT: addi [[REG1]], [[REG1]], 1
    // POWERPC-NEXT: add [[REG2]], [[REG2]], 6
    // POWERPC-NEXT: addi [[REG2]], [[REG2]], 32
    // POWERPC-NEXT: lfd 1, 0([[REG2]])
    // POWERPC-NEXT: stb [[REG1]], 1(3)
    // POWERPC-NEXT: blr
    // POWERPC-NEXT: .LBB0_2:
    // POWERPC-NEXT: lwz 4, 4(3)
    // POWERPC-NEXT: addi 4, 4, 7
    // POWERPC-NEXT: rlwinm [[REG3:[0-9]+]], 4, 0, 0, 28
    // POWERPC-NEXT: addi [[REG4:[0-9]+]], [[REG3]], 8
    // POWERPC-NEXT: stw [[REG4]], 4(3)
    // POWERPC-NEXT: li [[REG4]], 8
    // POWERPC-NEXT: lfd 1, 0([[REG3]])
    // POWERPC-NEXT: stb [[REG4]], 1(3)
    // POWERPC-NEXT: blr
    //
    // SPE: lbz 4, 0(3)
    // SPE-NEXT: addi 4, 4, 1
    // SPE-NEXT: rlwinm 5, 4, 0, 24, 30
    // SPE-NEXT: cmplwi 5, 6
    // SPE-NEXT: bgt 0, .LBB0_2
    // SPE-NEXT: lwz 5, 8(3)
    // SPE-NEXT: rlwinm 6, 4, 0, 0, 30
    // SPE-NEXT: rlwinm 4, 4, 2, 24, 28
    // SPE-NEXT: add 4, 5, 4
    // SPE-NEXT: addi 5, 6, 2
    // SPE-NEXT: evldd 4, 0(4)
    // SPE-NEXT: stb 5, 0(3)
    // SPE-NEXT: evmergehi 3, 4, 4
    // SPE-NEXT: blr
    // SPE-NEXT: .LBB0_2:
    // SPE-NEXT: lwz 4, 4(3)
    // SPE-NEXT: addi 4, 4, 7
    // SPE-NEXT: rlwinm 4, 4, 0, 0, 28
    // SPE-NEXT: addi 5, 4, 8
    // SPE-NEXT: stw 5, 4(3)
    // SPE-NEXT: li 5, 8
    // SPE-NEXT: evldd 4, 0(4)
    // SPE-NEXT: stb 5, 0(3)
    // SPE-NEXT: evmergehi 3, 4, 4
    // SPE-NEXT: blr
    //
    // POWERPC64: ld 4, 0(3)
    // POWERPC64-NEXT: lfd 1, 0(4)
    // POWERPC64-NEXT: addi 4, 4, 8
    // POWERPC64-NEXT: std 4, 0(3)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: lfd 1, 0(4)
    // POWERPC64LE-NEXT: addi 5, 4, 8
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: blr
    //
    // AIX: ld 4, 0(3)
    // AIX-NEXT: lfd 1, 0(4)
    // AIX-NEXT: addi 5, 4, 8
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // PPC32-DAG: lbz [[REG1:[0-9]+]], 0(3)
    // PPC32-DAG: mr 4, 3
    // PPC32-NEXT: cmplwi [[REG1]], 7
    // PPC32-NEXT: bgt 0, .LBB1_2
    // PPC32-NEXT: lwz [[REG2:[0-9]+]], 8(4)
    // PPC32-NEXT: rlwinm 6, [[REG1]], 2, 24, 29
    // PPC32-DAG: addi [[REG3:[0-9]+]], [[REG1]], 1
    // PPC32-DAG: add [[REG2]], [[REG2]], 6
    // PPC32-NEXT: lwz 3, 0([[REG2]])
    // PPC32-NEXT: stb [[REG3]], 0(4)
    // PPC32-NEXT: blr
    // PPC32-NEXT: .LBB1_2:
    // PPC32-NEXT: lwz [[REG4:[0-9]+]], 4(4)
    // PPC32-DAG: addi [[REG5:[0-9]+]], [[REG4]], 4
    // PPC32-DAG: stw [[REG5]], 4(4)
    // PPC32-DAG: li [[REG6:[0-9]+]], 8
    // PPC32-NEXT: lwz 3, 0([[REG4]])
    // PPC32-NEXT: stb [[REG6]], 0(4)
    // PPC32-NEXT: blr
    //
    // POWERPC64: ld 5, 0(3)
    // POWERPC64-NEXT: mr 4, 3
    // POWERPC64-NEXT: lwa 3, 4(5)
    // POWERPC64-NEXT: addi 5, 5, 8
    // POWERPC64-NEXT: std 5, 0(4)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: addi 5, 4, 8
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: lwa 3, 0(4)
    // POWERPC64LE-NEXT: blr
    //
    // AIX: ld 4, 0(3)
    // AIX-NEXT: addi 5, 4, 8
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: lwa 3, 4(4)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64
    //
    // PPC32: mr 5, 3
    // PPC32-NEXT: lbz 3, 0(3)
    // PPC32-NEXT: addi 3, 3, 1
    // PPC32-NEXT: rlwinm 4, 3, 0, 24, 30
    // PPC32-NEXT: cmplwi 4, 6
    // PPC32-NEXT: bgt 0, .LBB2_2
    // PPC32-NEXT: lwz 4, 8(5)
    // PPC32-NEXT: rlwinm 6, 3, 0, 0, 30
    // PPC32-NEXT: rlwinm 3, 3, 2, 24, 28
    // PPC32-NEXT: addi 6, 6, 2
    // PPC32-NEXT: add 4, 4, 3
    // PPC32-NEXT: lwz 3, 0(4)
    // PPC32-NEXT: lwz 4, 4(4)
    // PPC32-NEXT: stb 6, 0(5)
    // PPC32-NEXT: blr
    // PPC32-NEXT: .LBB2_2:
    // PPC32-NEXT: lwz 3, 4(5)
    // PPC32-NEXT: li 6, 8
    // PPC32-NEXT: addi 3, 3, 7
    // PPC32-NEXT: rlwinm 4, 3, 0, 0, 28
    // PPC32-NEXT: addi 3, 4, 8
    // PPC32-NEXT: stw 3, 4(5)
    // PPC32-NEXT: lwz 3, 0(4)
    // PPC32-NEXT: lwz 4, 4(4)
    // PPC32-NEXT: stb 6, 0(5)
    // PPC32-NEXT: blr
    //
    // POWERPC64: ld 5, 0(3)
    // POWERPC64-NEXT: mr 4, 3
    // POWERPC64-NEXT: ld 3, 0(5)
    // POWERPC64-NEXT: addi 5, 5, 8
    // POWERPC64-NEXT: std 5, 0(4)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: addi 5, 4, 8
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: ld 3, 0(4)
    // POWERPC64LE-NEXT: blr
    //
    // AIX: ld 4, 0(3)
    // AIX-NEXT: addi 5, 4, 8
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: ld 3, 0(4)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_pointer_width = "64")]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // POWERPC64-LABEL: read_i128
    // POWERPC64: ld 6, 0(3)
    // POWERPC64-NEXT: mr  5, 3
    // POWERPC64-NEXT: ld 3, 0(6)
    // POWERPC64-NEXT: ld 4, 8(6)
    // POWERPC64-NEXT: addi 6, 6, 16
    // POWERPC64-NEXT: std 6, 0(5)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE-LABEL: read_i128
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: addi 5, 4, 16
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: ld 3, 0(4)
    // POWERPC64LE-NEXT: ld 4, 8(4)
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_i128
    // AIX: ld 4, 0(3)
    // AIX-NEXT: addi 5, 4, 16
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: ld 3, 0(4)
    // AIX-NEXT: ld 4, 8(4)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_feature = "vsx")]
unsafe extern "C" fn read_f128(ap: &mut VaList<'_>) -> f128 {
    // POWERPC64LE-LABEL: read_f128
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: addi 4, 4, 15
    // POWERPC64LE-NEXT: rldicr 4, 4, 0, 59
    // POWERPC64LE-NEXT: lxvd2x 0, 0, 4
    // POWERPC64LE-NEXT: addi 4, 4, 16
    // POWERPC64LE-NEXT: std 4, 0(3)
    // POWERPC64LE-NEXT: xxswapd 34, 0
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_f128
    // AIX: ld 4, 0(3)
    // AIX-NEXT: addi 4, 4, 15
    // AIX-NEXT: rldicr 4, 4, 0, 59
    // AIX-NEXT: lxvw4x 34, 0, 4
    // AIX-NEXT: addi 5, 4, 16
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ppcf128(ap: &mut VaList<'_>) -> ppcf128 {
    // CHECK-LABEL: read_ppcf128
    //
    // POWERPC: stwu 1, -32(1)
    // POWERPC: lbz 5, 1(3)
    // POWERPC-NEXT: cmplwi 5, 6
    // POWERPC-NEXT: bgt 0, .LBB3_2
    // POWERPC-NEXT: lwz 4, 8(3)
    // POWERPC-NEXT: rlwinm 6, 5, 3, 24, 28
    // POWERPC-NEXT: addi 5, 5, 2
    // POWERPC-NEXT: add 4, 4, 6
    // POWERPC-NEXT: addi 4, 4, 32
    // POWERPC-NEXT: b .LBB3_3
    // POWERPC-NEXT: .LBB3_2:
    // POWERPC-NEXT: lwz 4, 4(3)
    // POWERPC-NEXT: addi 4, 4, 7
    // POWERPC-NEXT: rlwinm 4, 4, 0, 0, 28
    // POWERPC-NEXT: addi 5, 4, 16
    // POWERPC-NEXT: stw 5, 4(3)
    // POWERPC-NEXT: li 5, 8
    // POWERPC-NEXT: .LBB3_3:
    // POWERPC-NEXT: lwz 6, 4(4)
    // POWERPC-NEXT: stb 5, 1(3)
    // POWERPC-NEXT: stw 6, 28(1)
    // POWERPC-NEXT: lwz 3, 0(4)
    // POWERPC-NEXT: stw 3, 24(1)
    // POWERPC-NEXT: lwz 3, 12(4)
    // POWERPC-NEXT: lfd 1, 24(1)
    // POWERPC-NEXT: stw 3, 20(1)
    // POWERPC-NEXT: lwz 3, 8(4)
    // POWERPC-NEXT: stw 3, 16(1)
    // POWERPC-NEXT: lfd 2, 16(1)
    // POWERPC-NEXT: addi 1, 1, 32
    // POWERPC-NEXT: blr
    //
    // SPE: stwu 1, -32(1)
    // SPE: lbz 6, 0(4)
    // SPE-NEXT: cmplwi 6, 4
    // SPE-NEXT: bgt 0, .LBB3_2
    // SPE-NEXT: lwz 5, 8(4)
    // SPE-NEXT: rlwinm 7, 6, 2, 24, 29
    // SPE-NEXT: addi 6, 6, 4
    // SPE-NEXT: add 5, 5, 7
    // SPE-NEXT: b .LBB3_3
    // SPE-NEXT: .LBB3_2:
    // SPE-NEXT: lwz 5, 4(4)
    // SPE-NEXT: addi 6, 5, 16
    // SPE-NEXT: stw 6, 4(4)
    // SPE-NEXT: li 6, 8
    // SPE-NEXT: .LBB3_3:
    // SPE-NEXT: lwz 7, 4(5)
    // SPE-NEXT: stb 6, 0(4)
    // SPE-NEXT: li 6, 8
    // SPE-NEXT: stw 7, 20(1)
    // SPE-NEXT: lwz 4, 0(5)
    // SPE-NEXT: stw 4, 16(1)
    // SPE-NEXT: lwz 4, 12(5)
    // SPE-NEXT: stw 4, 28(1)
    // SPE-NEXT: lwz 4, 8(5)
    // SPE-NEXT: evldd 5, 16(1)
    // SPE-NEXT: stw 4, 24(1)
    // SPE-NEXT: evldd 4, 24(1)
    // SPE-NEXT: evstddx 4, 3, 6
    // SPE-NEXT: evstdd 5, 0(3)
    // SPE-NEXT: addi 1, 1, 32
    // SPE-NEXT: blr
    //
    // POWERPC64: ld 4, 0(3)
    // POWERPC64-NEXT: lfd 1, 0(4)
    // POWERPC64-NEXT: lfd 2, 8(4)
    // POWERPC64-NEXT: addi 4, 4, 16
    // POWERPC64-NEXT: std 4, 0(3)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: lfd 1, 0(4)
    // POWERPC64LE-NEXT: lfd 2, 8(4)
    // POWERPC64LE-NEXT: addi 5, 4, 16
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: blr
    //
    // AIX: ld 4, 0(3)
    // AIX-NEXT: lfd 1, 0(4)
    // AIX-NEXT: lfd 2, 8(4)
    // AIX-NEXT: addi 5, 4, 16
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_pointer_width = "64")]
unsafe extern "C" fn read_complex_f16(ap: &mut VaList<'_>) -> Complex<f16> {
    // POWERPC64-LABEL: read_complex_f16
    // POWERPC64: ld 6, 0(3)
    // POWERPC64-NEXT: mr 5, 3
    // POWERPC64-NEXT: lhz 3, 6(6)
    // POWERPC64-NEXT: lhz 4, 14(6)
    // POWERPC64-NEXT: addi 6, 6, 16
    // POWERPC64-NEXT: std 6, 0(5)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE-LABEL: read_complex_f16
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: addi 5, 4, 16
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: lhz 3, 0(4)
    // POWERPC64LE-NEXT: lhz 4, 8(4)
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_complex_f16
    // AIX: ld 4, 0(3)
    // AIX-NEXT: addi 5, 4, 16
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: lhz 3, 6(4)
    // AIX-NEXT: lhz 4, 14(4)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // PPC32-LABEL: read_complex_f32
    // PPC32: mr 5, 3
    // PPC32-NEXT: lbz 3, 0(3)
    // PPC32-NEXT: addi 3, 3, 1
    // PPC32-NEXT: rlwinm 4, 3, 0, 24, 30
    // PPC32-NEXT: cmplwi 4, 6
    // PPC32-NEXT: bgt 0, .LBB4_2
    // PPC32-NEXT: lwz 4, 8(5)
    // PPC32-NEXT: rlwinm 6, 3, 0, 0, 30
    // PPC32-NEXT: rlwinm 3, 3, 2, 24, 28
    // PPC32-NEXT: addi 6, 6, 2
    // PPC32-NEXT: add 4, 4, 3
    // PPC32-NEXT: lwz 3, 0(4)
    // PPC32-NEXT: lwz 4, 4(4)
    // PPC32-NEXT: stb 6, 0(5)
    // PPC32-NEXT: blr
    // PPC32-NEXT: .LBB4_2:
    // PPC32-NEXT: lwz 3, 4(5)
    // PPC32-NEXT: li 6, 8
    // PPC32-NEXT: addi 3, 3, 7
    // PPC32-NEXT: rlwinm 4, 3, 0, 0, 28
    // PPC32-NEXT: addi 3, 4, 8
    // PPC32-NEXT: stw 3, 4(5)
    // PPC32-NEXT: lwz 3, 0(4)
    // PPC32-NEXT: lwz 4, 4(4)
    // PPC32-NEXT: stb 6, 0(5)
    // PPC32-NEXT: blr
    //
    // POWERPC64-LABEL: read_complex_f32
    // POWERPC64: ld 4, 0(3)
    // POWERPC64-NEXT: lfs 1, 4(4)
    // POWERPC64-NEXT: lfs 2, 12(4)
    // POWERPC64-NEXT: addi 4, 4, 16
    // POWERPC64-NEXT: std 4, 0(3)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE-LABEL: read_complex_f32
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: lfs 1, 0(4)
    // POWERPC64LE-NEXT: lfs 2, 8(4)
    // POWERPC64LE-NEXT: addi 5, 4, 16
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_complex_f32
    // AIX: ld 4, 0(3)
    // AIX-NEXT: lfs 1, 4(4)
    // AIX-NEXT: lfs 2, 12(4)
    // AIX-NEXT: addi 5, 4, 16
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // PPC32-LABEL: read_complex_f64
    // PPC32: mr 7, 3
    // PPC32-NEXT: lbz 3, 0(3)
    // PPC32-NEXT: cmplwi 3, 4
    // PPC32-NEXT: bgt 0, .LBB5_2
    // PPC32-NEXT: lwz 4, 8(7)
    // PPC32-NEXT: rlwinm 5, 3, 2, 24, 29
    // PPC32-NEXT: addi 8, 3, 4
    // PPC32-NEXT: add 6, 4, 5
    // PPC32-NEXT: b .LBB5_3
    // PPC32-NEXT: .LBB5_2:
    // PPC32-NEXT: lwz 6, 4(7)
    // PPC32-NEXT: li 8, 8
    // PPC32-NEXT: addi 3, 6, 16
    // PPC32-NEXT: stw 3, 4(7)
    // PPC32-NEXT: .LBB5_3:
    // PPC32-NEXT: lwz 3, 0(6)
    // PPC32-NEXT: lwz 4, 4(6)
    // PPC32-NEXT: lwz 5, 8(6)
    // PPC32-NEXT: lwz 6, 12(6)
    // PPC32-NEXT: stb 8, 0(7)
    // PPC32-NEXT: blr
    //
    // POWERPC64-LABEL: read_complex_f64
    // POWERPC64: ld 4, 0(3)
    // POWERPC64-NEXT: lfd 1, 0(4)
    // POWERPC64-NEXT: lfd 2, 8(4)
    // POWERPC64-NEXT: addi 4, 4, 16
    // POWERPC64-NEXT: std 4, 0(3)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE-LABEL: read_complex_f64
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: lfd 1, 0(4)
    // POWERPC64LE-NEXT: lfd 2, 8(4)
    // POWERPC64LE-NEXT: addi 5, 4, 16
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_complex_f64
    // AIX: ld 4, 0(3)
    // AIX-NEXT: lfd 1, 0(4)
    // AIX-NEXT: lfd 2, 8(4)
    // AIX-NEXT: addi 5, 4, 16
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_feature = "vsx")]
unsafe extern "C" fn read_complex_f128(ap: &mut VaList<'_>) -> Complex<f128> {
    // POWERPC64LE-LABEL: read_complex_f128
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: li 5, 16
    // POWERPC64LE-NEXT: addi 4, 4, 15
    // POWERPC64LE-NEXT: rldicr 4, 4, 0, 59
    // POWERPC64LE-NEXT: lxvd2x 0, 0, 4
    // POWERPC64LE-NEXT: xxswapd 34, 0
    // POWERPC64LE-NEXT: lxvd2x 0, 4, 5
    // POWERPC64LE-NEXT: addi 4, 4, 32
    // POWERPC64LE-NEXT: std 4, 0(3)
    // POWERPC64LE-NEXT: xxswapd 35, 0
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_complex_f128
    // AIX: ld 4, 0(3)
    // AIX-NEXT: addi 4, 4, 15
    // AIX-NEXT: rldicr 4, 4, 0, 59
    // AIX-NEXT: addi 5, 4, 32
    // AIX-NEXT: lxvw4x 34, 0, 4
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: li 3, 16
    // AIX-NEXT: lxvw4x 35, 4, 3
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_ppcf128(ap: &mut VaList<'_>) -> Complex<ppcf128> {
    // PPC32-LABEL: read_complex_ppcf128
    // PPC32: mr 11, 3
    // PPC32-NEXT: lbz 3, 0(3)
    // PPC32-NEXT: cmplwi 3, 0
    // PPC32-NEXT: beq 0, .LBB6_2
    // PPC32-NEXT: lwz 10, 4(11)
    // PPC32-NEXT: addi 3, 10, 32
    // PPC32-NEXT: stw 3, 4(11)
    // PPC32-NEXT: b .LBB6_3
    // PPC32-NEXT: .LBB6_2:
    // PPC32-NEXT: lwz 10, 8(11)
    // PPC32-NEXT: .LBB6_3:
    // PPC32-NEXT: lwz 3, 0(10)
    // PPC32-NEXT: li 12, 8
    // PPC32-NEXT: lwz 4, 4(10)
    // PPC32-NEXT: lwz 5, 8(10)
    // PPC32-NEXT: lwz 6, 12(10)
    // PPC32-NEXT: lwz 7, 16(10)
    // PPC32-NEXT: lwz 8, 20(10)
    // PPC32-NEXT: lwz 9, 24(10)
    // PPC32-NEXT: lwz 10, 28(10)
    // PPC32-NEXT: stb 12, 0(11)
    // PPC32-NEXT: blr
    //
    // POWERPC64-LABEL: read_complex_ppcf128
    // POWERPC64: ld 4, 0(3)
    // POWERPC64-NEXT: lfd 1, 0(4)
    // POWERPC64-NEXT: lfd 2, 8(4)
    // POWERPC64-NEXT: lfd 3, 16(4)
    // POWERPC64-NEXT: lfd 4, 24(4)
    // POWERPC64-NEXT: addi 4, 4, 32
    // POWERPC64-NEXT: std 4, 0(3)
    // POWERPC64-NEXT: blr
    //
    // POWERPC64LE-LABEL: read_complex_ppcf128
    // POWERPC64LE: ld 4, 0(3)
    // POWERPC64LE-NEXT: lfd 1, 0(4)
    // POWERPC64LE-NEXT: lfd 2, 8(4)
    // POWERPC64LE-NEXT: lfd 3, 16(4)
    // POWERPC64LE-NEXT: lfd 4, 24(4)
    // POWERPC64LE-NEXT: addi 5, 4, 32
    // POWERPC64LE-NEXT: std 5, 0(3)
    // POWERPC64LE-NEXT: blr
    //
    // AIX-LABEL: read_complex_ppcf128
    // AIX: ld 4, 0(3)
    // AIX-NEXT: lfd 1, 0(4)
    // AIX-NEXT: lfd 2, 8(4)
    // AIX-NEXT: lfd 3, 16(4)
    // AIX-NEXT: lfd 4, 24(4)
    // AIX-NEXT: addi 5, 4, 32
    // AIX-NEXT: std 5, 0(3)
    // AIX-NEXT: blr
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // PPC32: read_ptr = read_i32
    // POWERPC64: read_ptr = read_i64
    // POWERPC64LE: read_ptr = read_i64
    ap.next_arg()
}
