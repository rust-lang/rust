// Regression test for COMISS/COMISD, UCOMIS*, MAX*/MIN* and scalar/vector
// CMP lowering in rustc_codegen_cranelift (Project Ferrum, backlog B17,
// batch c):
//   llvm.x86.sse2.{comieq,comilt,comile,comigt,comige,comineq,ucomi*}.sd
//   llvm.x86.sse.{comieq,...,ucomineq}.ss
//   llvm.x86.sse2.{max,min}.{pd,sd}, llvm.x86.sse.{max,min}.ss
//   llvm.x86.sse.cmp.ss, llvm.x86.sse2.cmp.sd
//
// Key semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/cmp-maxmin-semantica.md):
// - comi/ucomi return the quiet IEEE comparison result (0/1); NaN makes the
//   ordered predicates false and `neq` true; comi vs ucomi differ only in
//   exception signalling, never in the result;
// - max/min: (a > b) ? a : b / (a < b) ? a : b with ordered comparisons
//   (NaN or equal operands yield `b`); the scalar forms keep the upper
//   lanes from `a`;
// - scalar cmp: lane 0 gets the mask (all-ones or 0), upper lanes come
//   from `a`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
const NAN64: f64 = f64::from_bits(0x7ff8000000000000);
#[cfg(target_arch = "x86_64")]
const NAN32: f32 = f32::from_bits(0x7fc00000);

#[cfg(target_arch = "x86_64")]
fn check_comi() {
    unsafe {
        let a = _mm_set_sd(1.0);
        let b = _mm_set_sd(1.0);
        assert_eq!(_mm_comieq_sd(a, b), 1, "comieq(1,1) != 1");
        assert_eq!(_mm_comilt_sd(a, b), 0, "comilt(1,1) != 0");
        let c = _mm_set_sd(2.0);
        assert_eq!(_mm_comilt_sd(a, c), 1, "comilt(1,2) != 1");
        assert_eq!(_mm_comineq_sd(a, c), 1, "comineq(1,2) != 1");
        // NaN: ordered predicates false, neq true; comi == ucomi in result
        let n = _mm_set_sd(NAN64);
        assert_eq!(_mm_comieq_sd(n, a), 0, "comieq(nan,1) != 0");
        assert_eq!(_mm_comineq_sd(n, a), 1, "comineq(nan,1) != 1");
        assert_eq!(_mm_ucomieq_sd(n, a), 0, "ucomieq(nan,1) != 0");
        assert_eq!(_mm_ucomineq_sd(n, a), 1, "ucomineq(nan,1) != 1");
        // -0.0 == +0.0
        let z1 = _mm_set_sd(-0.0);
        let z2 = _mm_set_sd(0.0);
        assert_eq!(_mm_comieq_sd(z1, z2), 1, "comieq(-0,+0) != 1");
    }
}

#[cfg(target_arch = "x86_64")]
fn check_maxmin() {
    unsafe {
        let mut v = [0f64; 2];
        // scalar sd: NaN -> b; upper lane from a
        let a = _mm_set_pd(111.0, NAN64);
        let b = _mm_set_pd(222.0, 1.0);
        _mm_storeu_pd(v.as_mut_ptr() as *mut _, _mm_max_sd(a, b));
        assert_eq!(v[0].to_bits(), 1.0f64.to_bits(), "max_sd(nan,1) != 1");
        assert_eq!(v[1].to_bits(), 111.0f64.to_bits(), "max_sd upper != a");
        // -0.0 vs +0.0 -> b
        _mm_storeu_pd(
            v.as_mut_ptr() as *mut _,
            _mm_max_sd(_mm_set_pd(0.0, -0.0), _mm_set_pd(0.0, 0.0)),
        );
        assert_eq!(v[0].to_bits(), 0.0f64.to_bits(), "max_sd(-0,+0) != +0");
        // min_sd behaves like max_sd for NaN (yields b)
        _mm_storeu_pd(v.as_mut_ptr() as *mut _, _mm_min_sd(a, b));
        assert_eq!(v[0].to_bits(), 1.0f64.to_bits(), "min_sd(nan,1) != 1");
        // scalar ss
        let mut w = [0f32; 4];
        _mm_storeu_ps(w.as_mut_ptr() as *mut _, _mm_max_ss(_mm_set_ss(NAN32), _mm_set_ss(1.0)));
        assert_eq!(w[0].to_bits(), 1.0f32.to_bits(), "max_ss(nan,1) != 1");
        assert_eq!(w[1].to_bits(), 0.0f32.to_bits(), "max_ss upper != a");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
unsafe fn check_cmp_scalar() {
    let mut v = [0f32; 4];
    // lane 0 = mask, upper lanes from a
    let a = _mm_set_ps(4.0, 3.0, 2.0, 1.0);
    let b = _mm_set_ps(4.0, 3.0, 2.0, 99.0);
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, _mm_cmplt_ss(a, b));
    assert_eq!(v[0].to_bits(), 0xffffffff, "cmplt_ss mask != all-ones");
    assert_eq!(v[1].to_bits(), 2.0f32.to_bits(), "cmplt_ss lane1 != a");
    assert_eq!(v[3].to_bits(), 4.0f32.to_bits(), "cmplt_ss lane3 != a");
    // false predicate -> 0 mask, upper lanes still from the first operand
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, _mm_cmplt_ss(b, a));
    assert_eq!(v[0].to_bits(), 0x0, "cmplt_ss false mask != 0");
    assert_eq!(v[1].to_bits(), 2.0f32.to_bits(), "cmplt_ss lane1 != first operand");
    // unordered predicate with NaN
    _mm_storeu_ps(
        v.as_mut_ptr() as *mut _,
        _mm_cmpunord_ss(a, _mm_set_ps(4.0, 3.0, 2.0, NAN32)),
    );
    assert_eq!(v[0].to_bits(), 0xffffffff, "cmpunord_ss(nan) mask != all-ones");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        check_comi();
        check_maxmin();
        if is_x86_feature_detected!("sse") {
            check_cmp_scalar();
        }
        // The 256-bit (AVX) forms are covered by the Project Ferrum
        // differential test; this example stays on baseline+SSE features.
    }
    println!("cmp-maxmin ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("cmp-maxmin ok (skipped: not x86_64)");
}
