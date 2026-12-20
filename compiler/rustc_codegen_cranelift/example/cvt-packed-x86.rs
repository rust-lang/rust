// Regression test for packed double-to-int conversion lowering in
// rustc_codegen_cranelift (Project Ferrum, backlog B17, batch e):
//   llvm.x86.sse2.{cvtpd2dq,cvttpd2dq}
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/cvt-packed-semantica.md):
// - cvtpd2dq/cvttpd2dq convert the two packed doubles of a __m128d to two
//   i32, stored in the low 64 bits of the result with the upper bits zeroed;
// - cvtpd2dq rounds per the MXCSR rounding mode (default RN, half-to-even);
//   cvttpd2dq truncates toward zero;
// - out-of-range results yield the integer indefinite value (0x80000000).
//
// Baseline on x86_64 (SSE2), so no feature detection is required; the whole
// test is skipped on other architectures.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        // cvtpd2dq: round per MXCSR (default RN: half-to-even).
        let r = _mm_cvtpd_epi32(_mm_set_pd(3.5, 2.5)); // lanes [2.5, 3.5]
        let mut v = [0i32; 4];
        _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
        assert_eq!(v, [2, 4, 0, 0], "cvtpd2dq must round half-to-even, zero upper");

        // cvttpd2dq: truncate toward zero.
        let r = _mm_cvttpd_epi32(_mm_set_pd(-2.9, 2.9)); // lanes [2.9, -2.9]
        let mut v = [0i32; 4];
        _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
        assert_eq!(v, [2, -2, 0, 0], "cvttpd2dq must truncate toward zero");

        // Overflow yields the integer indefinite value.
        let r = _mm_cvtpd_epi32(_mm_set_pd(1e300, 1e300));
        let mut v = [0i32; 4];
        _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
        assert_eq!(v, [i32::MIN, i32::MIN, 0, 0], "cvtpd2dq overflow -> indefinite");

        println!("cvt-packed ok");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("cvt-packed ok (skipped: not x86_64)");
}
