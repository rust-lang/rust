// Regression test for the AVX batch lowering in rustc_codegen_cranelift
// (Project Ferrum, lote avx): vpermilvar/dp/rcp/rsqrt/cvt .256 forms,
// PTEST/VTEST flag intrinsics and sse41.ptestnzc. Full write-up in
// Project Ferrum documentation/avx-lote-semantica.md.
//
// Semantics (Intel SDM + LLVM X86ISelLowering.cpp + hardware
// verification):
// - PTEST family (integer): ZF = ((a & b) == 0), CF = ((~a & b) == 0),
//   over all bits; VTEST family (float): the same rules applied to the
//   sign bit of each element; z returns ZF, c returns CF and nzc
//   returns ZF=0 && CF=0;
// - vpermilvar permutes lanes with an index vector (dst doubles as the
//   data source);
// - vdpPS computes per-128-bit-lane dot products selected by imm8;
// - vrcpps/vrsqrtps are per-lane 14-bit approximations;
// - vcvtps2dq/vcvttps2dq convert 8 floats to 8 dwords (per lane);
//   vcvtpd2dq/vcvttpd2dq convert 4 doubles to 4 dwords (the destination
//   is 128 bits); overflow yields 0x80000000;
// - the 256-bit vector forms are lane-independent and lowered as two
//   128-bit halves (D-010 split); the flag forms are emulated with
//   scalar operations.
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/avx-lote-test). The sections are skipped
// when the CPU does not expose the required feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_ptest_flags() {
    // Documented rule: the intersection is neither all zeros nor all ones.
    let ones = _mm_set1_epi64x(-1);
    assert_eq!(_mm_testnzc_si128(ones, ones), 0, "testnzc: all ones -> 0");
    let a = _mm_set_epi64x(0, 1);
    assert_eq!(_mm_testnzc_si128(a, ones), 1, "testnzc: partial -> 1");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn check_vtest_flags() {
    // Float family: sign bit of each element of (a & b) / (~a & b).
    let zero = _mm256_setzero_pd();
    let neg0 = _mm256_set1_pd(-0.0);
    assert_eq!(_mm256_testz_pd(zero, zero), 1, "testz: 0&0 -> ZF=1");
    // -0.0 & +0.0 = 0 (sign bits clear) -> ZF=1.
    assert_eq!(_mm256_testz_pd(neg0, zero), 1, "testz: -0 & +0 -> ZF=1");
    assert_eq!(_mm256_testc_pd(zero, zero), 1, "testc: ~0 & 0 = 0 -> CF=1");
    // ~0 & -0.0 = -0.0 (sign bit set) -> CF=0.
    assert_eq!(_mm256_testc_pd(zero, neg0), 0, "testc: sign set -> CF=0");
    assert_eq!(_mm256_testnzc_pd(neg0, zero), 0, "testnzc: ZF=1 -> 0");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn check_permutevar() {
    let d = _mm_set_ps(4.0, 3.0, 2.0, 1.0); // lanes [1, 2, 3, 4]
    let ident = _mm_setr_epi32(0, 1, 2, 3);
    let rev = _mm_setr_epi32(3, 2, 1, 0);
    let bc = _mm_set1_epi32(0);
    let mut v = [0f32; 4];

    let r = _mm_permutevar_ps(d, ident);
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [1.0, 2.0, 3.0, 4.0], "permutevar identity");

    let r = _mm_permutevar_ps(d, rev);
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [4.0, 3.0, 2.0, 1.0], "permutevar reverse");

    let r = _mm_permutevar_ps(d, bc);
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [1.0; 4], "permutevar broadcast 0");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn check_dp_rcp() {
    // vdpPS 0xFF: full dot product per lane, broadcast to every lane.
    let da = _mm256_set_ps(4.0, 3.0, 2.0, 1.0, 40.0, 30.0, 20.0, 10.0);
    let db = _mm256_set_ps(40.0, 30.0, 20.0, 10.0, 4.0, 3.0, 2.0, 1.0);
    let r = _mm256_dp_ps::<0xFF>(da, db);
    let mut w = [0f32; 8];
    _mm256_storeu_ps(w.as_mut_ptr() as *mut _, r);
    // Lane 0: 10*1 + 20*2 + 30*3 + 40*4 = 300; lane 1 the same.
    assert_eq!(w, [300.0; 8], "vdpPS 0xFF dot products");

    // 14-bit approximations: rcp(4) ~ 0.25, rsqrt(4) ~ 0.5 (the exact
    // bits depend on the hardware implementation, hence the tolerance).
    let r = _mm256_rcp_ps(_mm256_set1_ps(4.0));
    _mm256_storeu_ps(w.as_mut_ptr() as *mut _, r);
    assert!((w[0] - 0.25).abs() < 1e-2, "vrcpps ~ 1/4");

    let r = _mm256_rsqrt_ps(_mm256_set1_ps(4.0));
    _mm256_storeu_ps(w.as_mut_ptr() as *mut _, r);
    assert!((w[0] - 0.5).abs() < 1e-2, "vrsqrtps ~ 1/2");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn check_cvt() {
    // lanes [1.5, -0.6, 0.6, 0.4, 2.5, 3.5, -2.5, -3.5].
    let f = _mm256_set_ps(-3.5, -2.5, 3.5, 2.5, 0.4, 0.6, -0.6, 1.5);
    let mut i = [0i32; 8];

    // MXCSR rounding (RN even): 1.5->2, -0.6->-1, 0.6->1, 0.4->0,
    // 2.5->2, 3.5->4, -2.5->-2, -3.5->-4.
    let r = _mm256_cvtps_epi32(f);
    _mm256_storeu_si256(i.as_mut_ptr() as *mut _, r);
    assert_eq!(i, [2, -1, 1, 0, 2, 4, -2, -4], "vcvtps2dq RN-even");

    // Truncation toward zero.
    let r = _mm256_cvttps_epi32(f);
    _mm256_storeu_si256(i.as_mut_ptr() as *mut _, r);
    assert_eq!(i, [1, 0, 0, 0, 2, 3, -2, -3], "vcvttps2dq truncates");

    // 4 doubles -> 4 dwords (128-bit destination); overflow -> 0x80000000.
    let dv = _mm256_set_pd(1e18, -2.5, 3.5, 2.5);
    let mut j = [0i32; 4];
    let r = _mm256_cvtpd_epi32(dv);
    _mm_storeu_si128(j.as_mut_ptr() as *mut _, r);
    assert_eq!(j, [2, 4, -2, i32::MIN], "vcvtpd2dq RN + overflow");

    let r = _mm256_cvttpd_epi32(dv);
    _mm_storeu_si128(j.as_mut_ptr() as *mut _, r);
    assert_eq!(j, [2, 3, -2, i32::MIN], "vcvttpd2dq truncates + overflow");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("sse4.1") {
            check_ptest_flags();
        }
        if is_x86_feature_detected!("avx") {
            check_vtest_flags();
            check_permutevar();
            check_dp_rcp();
            check_cvt();
        }
    }
    println!("avx ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("avx ok (skipped: not x86_64)");
}