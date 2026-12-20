// Regression test for ROUNDPS/ROUNDPD/ROUNDSS/ROUNDSD (SSE4.1) and
// VROUNDPS/VROUNDPD (AVX 256-bit) lowering in rustc_codegen_cranelift
// (Project Ferrum, backlog B17, batch d).
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/round-semantica.md):
// - imm8[1:0] selects the per-lane rounding mode:
//     0 = nearest-even, 1 = floor (toward -inf),
//     2 = ceiling (toward +inf), 3 = truncate (toward 0);
// - imm8[2] (MC): when set, the MXCSR rounding-mode field overrides
//   imm8[1:0] (MXCSR reset default is nearest-even);
// - NaN keeps its sign (quietised); infinities and signed zeros are
//   preserved; the scalar forms round lane 0 of the second operand and
//   keep the upper lanes from the first.
//
// The 256-bit forms are lowered by rustc_codegen_cranelift as two
// independent 128-bit rounds (VROUNDPS/VROUNDPD round each 128-bit lane
// group independently), which is bit-identical to the hardware instruction.
//
// Sections are skipped when the CPU does not expose the feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_round_ps128() {
    // nearest-even (mode 0): ties go to the even neighbour.
    let r = _mm_round_ps::<0>(_mm_set_ps(3.5, 2.5, -2.5, -1.5));
    let mut v = [0f32; 4];
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-2.0, -2.0, 2.0, 4.0], "round_ps nearest-even mismatch");

    // floor (mode 1), ceiling (mode 2), truncate (mode 3).
    let r = _mm_round_ps::<1>(_mm_set_ps(2.5, -2.5, 1.5, -1.5));
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-2.0, 1.0, -3.0, 2.0], "round_ps floor mismatch");
    let r = _mm_round_ps::<2>(_mm_set_ps(2.5, -2.5, 1.5, -1.5));
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-1.0, 2.0, -2.0, 3.0], "round_ps ceiling mismatch");
    let r = _mm_round_ps::<3>(_mm_set_ps(2.5, -2.5, 1.5, -1.5));
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-1.0, 1.0, -2.0, 2.0], "round_ps truncate mismatch");

    // integral values are unchanged in every mode.
    let r = _mm_round_ps::<3>(_mm_set_ps(-3.0, 0.0, 7.0, 2.0));
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [2.0, 7.0, 0.0, -3.0], "round_ps integral changed");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_round_specials128() {
    let mut v = [0f32; 4];
    // NaN keeps its sign (quietised); +-inf and signed zeros are preserved.
    let nan = f32::from_bits(0x7fc00000);
    let neg_nan = f32::from_bits(0xffc00000);
    let r = _mm_round_ps::<3>(_mm_set_ps(nan, neg_nan, -0.0, f32::INFINITY));
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0], f32::INFINITY, "round_ps +inf changed");
    assert_eq!(v[1].to_bits(), 0x80000000, "round_ps -0 sign lost");
    assert!(v[2].is_nan() && v[2].is_sign_negative(), "round_ps -NaN sign lost");
    assert!(v[3].is_nan() && !v[3].is_sign_negative(), "round_ps +NaN sign lost");

    // MC mode (imm8 bit 2): MXCSR default is nearest-even, so MC behaves
    // like mode 0 even though imm8[1:0] would ask for truncate.
    let r = _mm_round_ps::<4>(_mm_set_ps(2.5, -2.5, 1.5, -1.5));
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-2.0, 2.0, -2.0, 2.0], "round_ps MC (nearest-even) mismatch");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,sse4.2")]
unsafe fn check_round_scalar128() {
    let mut v = [0f32; 4];
    // roundss: lane 0 comes from rounding b's lane 0; upper lanes come from a.
    let a = _mm_set_ps(9.0, 8.0, 7.0, 100.0);
    let b = _mm_set_ps(0.0, 0.0, 0.0, 2.5);
    let r = _mm_round_ss::<1>(a, b); // floor(2.5) = 2.0
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0], 2.0, "round_ss floor lane0 mismatch");
    assert_eq!(&v[1..], &[7.0, 8.0, 9.0], "round_ss upper lanes must come from a");

    // roundsd on doubles.
    let mut d = [0f64; 2];
    let a = _mm_set_pd(4.0, 100.0);
    let b = _mm_set_pd(0.0, -2.5);
    let r = _mm_round_sd::<1>(a, b); // floor(-2.5) = -3.0
    _mm_storeu_pd(d.as_mut_ptr() as *mut _, r);
    assert_eq!(d[0], -3.0, "round_sd floor lane0 mismatch");
    assert_eq!(d[1], 4.0, "round_sd upper lane must come from a");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn check_round_ps256() {
    let mut v = [0f32; 8];
    // nearest-even (mode 0) across all 8 lanes.
    let r = _mm256_round_ps::<0>(_mm256_set_ps(3.5, 2.5, -2.5, -1.5, 0.5, 1.5, -1.5, -2.5));
    _mm256_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-2.0, -2.0, 2.0, 0.0, -2.0, -2.0, 2.0, 4.0], "vround_ps RN mismatch");

    // floor / ceiling / truncate agree with the 128-bit semantics per half.
    let r = _mm256_round_ps::<1>(_mm256_set1_ps(2.5));
    _mm256_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert!(v.iter().all(|&x| x == 2.0), "vround_ps floor mismatch");
    let r = _mm256_round_ps::<2>(_mm256_set1_ps(-1.5));
    _mm256_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert!(v.iter().all(|&x| x == -1.0), "vround_ps ceiling mismatch");
    let r = _mm256_round_ps::<3>(_mm256_set1_ps(-2.5));
    _mm256_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert!(v.iter().all(|&x| x == -2.0), "vround_ps truncate mismatch");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn check_round_pd256() {
    let mut v = [0f64; 4];
    let r = _mm256_round_pd::<0>(_mm256_set_pd(3.5, 2.5, -2.5, -1.5));
    _mm256_storeu_pd(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-2.0, -2.0, 2.0, 4.0], "vround_pd nearest-even mismatch");
    let r = _mm256_round_pd::<3>(_mm256_set1_pd(2.5));
    _mm256_storeu_pd(v.as_mut_ptr() as *mut _, r);
    assert!(v.iter().all(|&x| x == 2.0), "vround_pd truncate mismatch");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("sse4.1") {
            check_round_ps128();
            check_round_specials128();
        }
        if is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("sse4.2") {
            check_round_scalar128();
        }
        if is_x86_feature_detected!("avx") {
            check_round_ps256();
            check_round_pd256();
        }
    }
    println!("round ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("round ok (skipped: not x86_64)");
}
