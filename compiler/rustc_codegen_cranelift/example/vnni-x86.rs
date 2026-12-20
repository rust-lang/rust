// Regression test for Intel AVX-VNNI lowering in rustc_codegen_cranelift
// (Project Ferrum, batch B18):
//   llvm.x86.avx512.vpdp{busd,busds,wssd,wssds}.{128,256}. The
//   .128/.256 forms are the AVX-VNNI extension (VEX encoding; hardware
//   `avx_vnni`); the .512 form remains blocked (B-004). The 24
//   `llvm.x86.avx2.vpdp*` names belong to the AMD AVX-VNNI-INT8
//   extension (`avxvnniint8`), not exposed by this hardware (B-005).
//
// Semantics (Intel SDM + hardware verification; full write-up in
// Project Ferrum documentation/vnni-intel-semantica.md):
// - vpdpbusd: per dword lane, four u8*s8 products summed plus src
//   (lane 0 of the case below: 1*10 + 2*20 + 3*30 + 4*40 = 300);
// - vpdpwssd: per dword lane, two s16*s16 products summed plus src
//   (1*(-1) + 2*2 = 3);
// - the `s` variants saturate the final 32-bit result (two products of
//   (-32768)*(-32768) = 2^30 each sum to 2^31 and clamp to i32::MAX);
// - the 256-bit forms are lane-independent (D-010 split).
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/vnni-test). The sections are skipped when
// the CPU does not expose AVX-VNNI.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni")]
unsafe fn check_dpbusd() {
    let src0 = _mm_setr_epi32(0, 0, 0, 0);
    let a = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    let b = _mm_setr_epi8(10, 20, 30, 40, -10, -20, -30, -40, 1, 2, 3, 4, 5, 6, 7, 8);

    // Lane 0: 1*10 + 2*20 + 3*30 + 4*40 = 300; lane 1: 5*(-10) + ... = -700.
    let r = _mm_dpbusd_avx_epi32(src0, a, b);
    let mut v = [0i32; 4];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [300, -700, 110, 382], "dpbusd lane sums");

    // Large sum that stays within i32: 4 * (255 * 127) = 129540.
    let r = _mm_dpbusds_avx_epi32(src0, _mm_set1_epi8(-1), _mm_set1_epi8(127));
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [129540; 4], "dpbusds large sum");

    // 256-bit: lanes 4..7 add src=7 to the same per-lane pattern.
    let src256 = _mm256_setr_epi32(0, 0, 0, 0, 7, 7, 7, 7);
    let a256 = _mm256_setr_epi8(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 13, 14, 15, 16,
    );
    let b256 = _mm256_setr_epi8(
        10, 20, 30, 40, -10, -20, -30, -40, 1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 30, 40, -10, -20,
        -30, -40, 1, 2, 3, 4, 5, 6, 7, 8,
    );
    let r = _mm256_dpbusd_avx_epi32(src256, a256, b256);
    let mut w = [0i32; 8];
    _mm256_storeu_si256(w.as_mut_ptr() as *mut _, r);
    assert_eq!(w, [300, -700, 110, 382, 307, -693, 117, 389], "dpbusd 256-bit lanes");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni")]
unsafe fn check_dpwssd() {
    let src0 = _mm_setr_epi32(0, 0, 0, 0);
    let aw = _mm_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8);
    let bw = _mm_setr_epi16(-1, 2, -3, 4, -5, 6, -7, 8);

    // Two word products per dword lane: 1*(-1) + 2*2 = 3, etc.
    let r = _mm_dpwssd_avx_epi32(src0, aw, bw);
    let mut v = [0i32; 4];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [3, 7, 11, 15], "dpwssd lane sums");

    // Saturation: (-32768)*(-32768) = 2^30 per product, two sum to 2^31
    // and clamp to i32::MAX.
    let r = _mm_dpwssds_avx_epi32(src0, _mm_set1_epi16(-32768), _mm_set1_epi16(-32768));
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [i32::MAX; 4], "dpwssds saturates at i32::MAX");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("avxvnni") {
            check_dpbusd();
            check_dpwssd();
        }
    }
    println!("vnni ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("vnni ok (skipped: not x86_64)");
}