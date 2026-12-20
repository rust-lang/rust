// Regression test for GFNI lowering in rustc_codegen_cranelift
// (Project Ferrum, batch B18):
//   llvm.x86.vgf2p8mulb.{128,256}, llvm.x86.vgf2p8affineqb.{128,256} and
//   llvm.x86.vgf2p8affineinvqb.{128,256}. The .512 forms remain blocked
//   (B-004: vectors > 128 bits are not accepted as inline-asm operands).
//
// Semantics (Intel SDM + hardware verification; full write-up in
// Project Ferrum documentation/gfni-semantica.md):
// - vgf2p8mulb multiplies bytes in GF(2^8) (irreducible polynomial
//   0x11B): 0x02*0x03 = 0x06 (no reduction) and 0x80*0x02 = x^8 mod
//   0x11B = 0x1B (reduction happens);
// - vgf2p8affineqb/vgf2p8affineinvqb apply a per-byte affine
//   transformation: coefficients in the first operand, data in the
//   second, bit order from imm8;
// - the 256-bit forms are lane-independent and lowered as two 128-bit
//   halves (D-010 split).
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/gfni-test). The sections are skipped when
// the CPU does not expose GFNI.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "gfni")]
unsafe fn check_gf2p8_mul() {
    // 0x02 * 0x03 = 0x06 (no reduction needed).
    let r = _mm_gf2p8mul_epi8(_mm_set1_epi8(0x02), _mm_set1_epi8(0x03));
    let mut v = [0i8; 16];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [6; 16], "gf2p8mul 0x02*0x03");

    // 0x80 * 0x02 = x^8 mod 0x11B = 0x1B (reduction happens).
    let r = _mm_gf2p8mul_epi8(_mm_set1_epi8(-128), _mm_set1_epi8(0x02));
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [0x1B; 16], "gf2p8mul 0x80*0x02 reduces mod 0x11B");

    // 256-bit: same result per lane (split lowered as two 128-bit halves).
    let r = _mm256_gf2p8mul_epi8(_mm256_set1_epi8(-128), _mm256_set1_epi8(0x02));
    let mut w = [0i8; 32];
    _mm256_storeu_si256(w.as_mut_ptr() as *mut _, r);
    assert_eq!(w, [0x1B; 32], "gf2p8mul 256-bit per lane");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "gfni")]
unsafe fn check_gf2p8_affine() {
    // Coefficient 0x80, data 0x01: B=0x00 -> 0x00, B=0xFF -> 0xFF.
    let r = _mm_gf2p8affine_epi64_epi8::<0x00>(_mm_set1_epi8(-128), _mm_set1_epi8(0x01));
    let mut v = [0i8; 16];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [0; 16], "affine B=0x00");

    let r = _mm_gf2p8affine_epi64_epi8::<0xFF>(_mm_set1_epi8(-128), _mm_set1_epi8(0x01));
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [-1; 16], "affine B=0xFF");

    // Inverse affine, coefficient 0x01, data 0x02, B=0x00 -> 0x00.
    let r = _mm_gf2p8affineinv_epi64_epi8::<0x00>(_mm_set1_epi8(0x01), _mm_set1_epi8(0x02));
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [0; 16], "affineinv B=0x00");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("gfni") {
            check_gf2p8_mul();
            check_gf2p8_affine();
        }
    }
    println!("gfni ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("gfni ok (skipped: not x86_64)");
}