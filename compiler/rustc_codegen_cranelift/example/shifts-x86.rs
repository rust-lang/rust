// Regression test for variable-shift and PSIGN lowering in
// rustc_codegen_cranelift (Project Ferrum, backlog B17, batches a+b):
//   llvm.x86.sse2.{psll,psrl,psra}.{w,d,q}        (legacy SSE2)
//   llvm.x86.avx2.{psll,psrl,psra}.{w,d,q}        (VEX 256-bit, 128-bit count)
//   llvm.x86.avx2.{psllv,psrlv,psrav}.{d,q}[.256] (per-lane counts)
//   llvm.x86.avx2.psign.{b,w,d}, llvm.x86.ssse3.psign.{b,w,d}.128
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/shifts-semantica.md):
// - shared-count shifts: the count is the LOW 64 BITS of the count operand,
//   shared by all lanes; count >= lane width zeroes the result (psll/psrl)
//   or sign-fills it (psra);
// - per-lane shifts (VPSLLVD/Q, VPSRLVD/Q, VPSRAVD): per-lane unsigned
//   counts, same width rules;
// - PSIGN: sign of b selects a / -a (wrapping) / 0.
//
// Sections are skipped when the CPU does not expose the feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn check_legacy_shared_count() {
    unsafe {
        // 16-bit: only word0 of the count matters (low 64 bits shared).
        let r = _mm_sll_epi16(_mm_set1_epi16(1), _mm_setr_epi16(2, 0, 0, 0, 0, 0, 0, 0));
        assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 4, "sll_epi16(1,[2,0..]) != 4");
        // broadcast count 1 => low64 = 0x0001000100010001 >= 16 => zero
        let r = _mm_sll_epi16(_mm_set1_epi16(1), _mm_set1_epi16(1));
        assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 0, "sll_epi16(1,1s) != 0");
        // count 0 => identity
        let r = _mm_sll_epi16(_mm_set1_epi16(7), _mm_set1_epi16(0));
        assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 7, "sll_epi16 identity broken");
        // words 4-7 ignored
        let r = _mm_sll_epi16(_mm_set1_epi16(1), _mm_setr_epi16(0, 0, 0, 0, 1, 0, 0, 0));
        assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 1, "upper words must be ignored");
        // psra sign-fill for count >= width: positive -> 0, negative -> -1
        let r = _mm_sra_epi16(_mm_set1_epi16(5), _mm_set1_epi16(1));
        assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 0, "sra_epi16(5, big) != 0");
        let r = _mm_sra_epi16(_mm_set1_epi16(-5), _mm_set1_epi16(1));
        assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 0xFFFF, "sra_epi16(-5, big) != -1");
        // 32-bit: only dword0 matters
        let r = _mm_sll_epi32(_mm_set1_epi32(1), _mm_setr_epi32(3, 0, 0, 0));
        assert_eq!(_mm_cvtsi128_si32(r), 8, "sll_epi32(1,[3,0..]) != 8");
        let r = _mm_sll_epi32(_mm_set1_epi32(1), _mm_setr_epi32(0, 1, 0, 0));
        assert_eq!(_mm_cvtsi128_si32(r), 0, "sll_epi32(1,[0,1..]) != 0");
        // 64-bit: only qword0 matters
        let r = _mm_sll_epi64(_mm_set1_epi64x(1), _mm_set_epi64x(1, 0));
        assert_eq!(_mm_cvtsi128_si32(r), 1, "sll_epi64 must ignore qword1");
        let r = _mm_sll_epi64(_mm_set1_epi64x(1), _mm_set1_epi64x(1));
        assert_eq!(_mm_cvtsi128_si32(r), 2, "sll_epi64(1,1) != 2");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn check_psign128() {
    // sign of b: positive -> a, negative -> -a (wrapping), zero -> 0
    let r = _mm_sign_epi16(_mm_set1_epi16(5), _mm_set1_epi16(-3));
    assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 0xFFFB, "sign_epi16(5,-3) != -5");
    let r = _mm_sign_epi16(_mm_set1_epi16(5), _mm_set1_epi16(0));
    assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 0, "sign_epi16(5,0) != 0");
    let r = _mm_sign_epi16(_mm_set1_epi16(5), _mm_set1_epi16(3));
    assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 5, "sign_epi16(5,3) != 5");
    // wrapping negation, not saturation
    let r = _mm_sign_epi16(_mm_set1_epi16(-32768), _mm_set1_epi16(-1));
    assert_eq!(_mm_cvtsi128_si32(r) & 0xFFFF, 0x8000, "sign_epi16(MIN,-1) must wrap");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,sse4.2")]
unsafe fn check_per_lane128() {
    // per-lane counts: < width shifts, >= width zeroes / sign-fills
    let r = _mm_sllv_epi32(_mm_set1_epi32(1), _mm_setr_epi32(0, 1, 31, 32));
    let mut v = [0i32; 4];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [1, 2, -2147483648, 0], "sllv_epi32 per-lane mismatch");
    let r = _mm_srav_epi32(_mm_set1_epi32(-1), _mm_setr_epi32(0, 1, 31, 32));
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-1, -1, -1, -1], "srav_epi32 sign-fill mismatch");
    let r = _mm_sllv_epi64(_mm_set1_epi64x(1), _mm_set1_epi64x(63));
    assert_eq!(_mm_cvtsi128_si32(r) as u32 as i64, 0, "sllv_epi64(1,63) low != 0");
    let r = _mm_sllv_epi64(_mm_set1_epi64x(1), _mm_set1_epi64x(64));
    assert_eq!(_mm_cvtsi128_si32(r), 0, "sllv_epi64(1,64) != 0");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn check_avx2() {
    // VEX 256-bit shared-count: 128-bit count operand, low 64 shared by both halves
    let r = _mm256_sll_epi16(_mm256_set1_epi16(1), _mm_setr_epi16(2, 0, 0, 0, 0, 0, 0, 0));
    let mut v = [0i16; 16];
    _mm256_storeu_si256(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0], 4, "avx2 sll_epi16 lane0 != 4");
    assert_eq!(v[8], 4, "avx2 sll_epi16 lane8 != 4 (both halves share count)");
    // per-lane 256-bit
    let r = _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_setr_epi32(0, 1, 31, 32, 0, 0, 0, 0));
    let mut w = [0i32; 8];
    _mm256_storeu_si256(w.as_mut_ptr() as *mut _, r);
    assert_eq!(&w[..4], &[1, 2, -2147483648, 0], "avx2 sllv_epi32 mismatch");
    // psign 256-bit with wrapping
    let r = _mm256_sign_epi16(_mm256_set1_epi16(-32768), _mm256_set1_epi16(-1));
    _mm256_storeu_si256(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0], -32768, "avx2 sign_epi16(MIN,-1) must wrap");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        check_legacy_shared_count();
        if is_x86_feature_detected!("ssse3") {
            check_psign128();
        }
        if is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("sse4.2") {
            check_per_lane128();
        }
        if is_x86_feature_detected!("avx2") {
            check_avx2();
        }
    }
    println!("shifts ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("shifts ok (skipped: not x86_64)");
}
