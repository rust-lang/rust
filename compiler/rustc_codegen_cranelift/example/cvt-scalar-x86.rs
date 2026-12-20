// Regression test for scalar float-to-int and double-to-float conversion
// lowering in rustc_codegen_cranelift (Project Ferrum, backlog B17, batch e,
// part 2):
//   llvm.x86.sse.{cvtss2si,cvttss2si}
//   llvm.x86.sse2.{cvtsd2si,cvttsd2si,cvtsd2ss}
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/cvt-scalar-semantica.md):
// - cvtss2si/cvttss2si convert the low float of a __m128 to i32;
//   cvtsd2si/cvttsd2si convert the low double of a __m128d to i32;
// - the `t` forms truncate toward zero, the others round per the MXCSR
//   rounding mode (default RN, half-to-even);
// - out-of-range results yield the integer indefinite value (0x80000000),
//   produced by the hardware instruction itself;
// - cvtsd2ss converts the low double to a single and stores it in the low
//   lane of the destination, preserving the upper lanes exactly.
//
// All of these are baseline on x86_64 (SSE/SSE2), so no feature detection is
// required; the whole test is skipped on other architectures.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        // float -> int32 with rounding (default MXCSR RN: half-to-even).
        assert_eq!(_mm_cvtss_si32(_mm_set_ss(2.5)), 2);
        assert_eq!(_mm_cvtss_si32(_mm_set_ss(3.5)), 4);
        assert_eq!(_mm_cvtss_si32(_mm_set_ss(-2.5)), -2);

        // float -> int32 truncating toward zero.
        assert_eq!(_mm_cvttss_si32(_mm_set_ss(2.7)), 2);
        assert_eq!(_mm_cvttss_si32(_mm_set_ss(-2.7)), -2);

        // float -> int32 overflow yields the integer indefinite value.
        assert_eq!(_mm_cvtss_si32(_mm_set_ss(1e30)), i32::MIN);

        // double -> int32 with rounding.
        assert_eq!(_mm_cvtsd_si32(_mm_set_sd(2.5)), 2);
        assert_eq!(_mm_cvtsd_si32(_mm_set_sd(3.5)), 4);

        // double -> int32 truncating toward zero.
        assert_eq!(_mm_cvttsd_si32(_mm_set_sd(2.9)), 2);
        assert_eq!(_mm_cvttsd_si32(_mm_set_sd(-2.9)), -2);

        // double -> int32 overflow yields the integer indefinite value.
        assert_eq!(_mm_cvtsd_si32(_mm_set_sd(1e300)), i32::MIN);

        // cvtsd2ss: low double -> low float lane, upper lanes preserved.
        let dst = _mm_set_ps(300.0, 200.0, 100.0, 1.0); // lanes [1, 100, 200, 300]
        let r = _mm_cvtsd_ss(dst, _mm_set_sd(42.5));
        let mut v = [0f32; 4];
        _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
        assert_eq!(v[0], 42.5, "cvtsd2ss must convert the low double");
        assert_eq!(&v[1..], &[100.0, 200.0, 300.0], "cvtsd2ss must preserve upper lanes");

        println!("cvt-scalar ok");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("cvt-scalar ok (skipped: not x86_64)");
}
