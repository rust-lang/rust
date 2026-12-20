// Regression test for memory fences and approximate reciprocal / reciprocal
// square root lowering in rustc_codegen_cranelift (Project Ferrum, backlog
// B17, batch e):
//   llvm.x86.sse.sfence, llvm.x86.sse2.{lfence,mfence}
//   llvm.x86.sse.{rcp,rsqrt}.{ps,ss}
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/fences-rcp-rsqrt-semantica.md):
// - fences are single instructions with no operands/result; reaching past
//   them proves they did not trap;
// - RCPPS/RSQRTPS approximate 1/x and 1/sqrt(x) per lane with a small
//   relative error (< 2^-12 per the SDM), so they are checked with a
//   tolerance rather than exact bits (the exact approximation is
//   implementation-defined);
// - RCPSS/RSQRTSS round lane 0 and preserve the upper lanes of the operand
//   exactly (structural guarantee).
//
// All of these are baseline on x86_64 (SSE/SSE2), so no feature detection is
// required; the whole test is skipped on other architectures.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        // Fences: no result; getting here means none of them trapped.
        _mm_sfence();
        _mm_lfence();
        _mm_mfence();

        // Packed reciprocal: rcp(x) is within a small relative error of 1/x.
        let r = _mm_rcp_ps(_mm_set1_ps(4.0));
        let mut v = [0f32; 4];
        _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
        for &x in &v {
            assert!((x - 0.25).abs() < 1e-3, "rcp_ps(4.0) != ~0.25 (got {})", x);
        }
        // Packed reciprocal square root: rsqrt(4.0) is within tolerance of 0.5.
        let r = _mm_rsqrt_ps(_mm_set1_ps(4.0));
        _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
        for &x in &v {
            assert!((x - 0.5).abs() < 1e-3, "rsqrt_ps(4.0) != ~0.5 (got {})", x);
        }
        // Reciprocal of a power of two stays close to the exact value.
        let r = _mm_rcp_ps(_mm_set1_ps(16.0));
        _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
        for &x in &v {
            assert!((x - 0.0625).abs() < 1e-4, "rcp_ps(16.0) != ~0.0625 (got {})", x);
        }

        // Scalar forms: lane 0 is approximated, upper lanes are preserved exactly.
        let b = _mm_set_ps(100.0, 200.0, 300.0, 25.0); // lanes [25, 300, 200, 100]
        let r = _mm_rcp_ss(b);
        _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
        assert!((v[0] - 0.04).abs() < 1e-3, "rcp_ss lane0 != ~0.04 (got {})", v[0]);
        assert_eq!(&v[1..], &[300.0, 200.0, 100.0], "rcp_ss must preserve upper lanes");
        let r = _mm_rsqrt_ss(b);
        _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
        assert!((v[0] - 0.2).abs() < 1e-3, "rsqrt_ss lane0 != ~0.2 (got {})", v[0]);
        assert_eq!(&v[1..], &[300.0, 200.0, 100.0], "rsqrt_ss must preserve upper lanes");

        println!("fences-rcp-rsqrt ok");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("fences-rcp-rsqrt ok (skipped: not x86_64)");
}
