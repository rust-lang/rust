// Regression test for SSE4.2 string/text comparison lowering in
// rustc_codegen_cranelift (Project Ferrum, backlog B18):
//   llvm.x86.sse42.{pcmpestr,pcmpistr}{z,c,s,o,a}128, pcmpistri128 and
//   pcmpistrm128 (the base pcmpestri128/pcmpestrm128 arms predate this
//   batch and are exercised by the differential test as well).
//
// Semantics (Intel SDM + LLVM 23.1.5 X86ISelLowering.cpp; full write-up in
// Project Ferrum documentation/pcmpestri-semantica.md):
// - each variant lowers to the pcmpestri/pcmpistri/pcmpistrm instruction
//   plus a `set<cc>` over the flags it produces, zero-extended to i32:
//   z -> ZF, c -> CF, s -> SF, o -> OF, a -> (CF=0 && ZF=0);
// - the signed family (pcmpestri) consumes the lengths la/lb through
//   EAX/EDX; the unsigned family (pcmpistr*) takes no lengths;
// - per the stdarch docs: z reports "1 if any character in b was null",
//   s reports "1 if any character in a was null", c reports "the mask
//   was non-zero" and o reports bit 0 of the resulting mask;
// - pcmpistrm128 returns the comparison mask in XMM0.
//
// The expected values below were verified on hardware through the
// LLVM x Cranelift differential (experiments/pcmpestri-test).
//
// The sections are skipped when the CPU does not expose SSE4.2.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn check_signed_variants() {
    // Equal strings with no null bytes anywhere (EQ_EACH, imm8 = 0x08):
    // the mask is all-ones (c = 1), bit 0 of the mask is set (o = 1) and
    // neither string contains a null (z = s = 0); `a` additionally
    // requires a zero mask, so it is 0.
    let a = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    let b = a;
    assert_eq!(_mm_cmpestrz::<0x08>(a, 16, b, 16), 0, "no null in b");
    assert_eq!(_mm_cmpestrc::<0x08>(a, 16, b, 16), 1, "mask non-zero");
    assert_eq!(_mm_cmpestrs::<0x08>(a, 16, b, 16), 0, "no null in a");
    assert_eq!(_mm_cmpestro::<0x08>(a, 16, b, 16), 1, "mask bit 0 set");
    assert_eq!(_mm_cmpestra::<0x08>(a, 16, b, 16), 0, "mask not zero");

    // Strings differing at index 2 with negative polarity (imm8 = 0x18):
    // the index result reports the first difference (2) and the mask bit
    // 0 is inverted (o = 0).
    let b2 = _mm_setr_epi8(1, 2, 9, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    assert_eq!(_mm_cmpestri::<0x18>(a, 16, b2, 16), 2, "first difference index");
    assert_eq!(_mm_cmpestro::<0x18>(a, 16, b2, 16), 0, "inverted mask bit 0");

    // A null inside b's length reports z = 1 ("any character in b was
    // null"); a null inside a's length reports s = 1.
    let b3 = _mm_setr_epi8(1, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    assert_eq!(_mm_cmpestrz::<0x08>(a, 16, b3, 8), 1, "null in b within length");

    let a4 = _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    assert_eq!(_mm_cmpestrs::<0x08>(a4, 8, b, 16), 1, "null in a within length");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn check_unsigned_variants() {
    // The unsigned family takes no lengths: pcmpistri compares the whole
    // vectors. Equal operands give an all-ones mask (bytes 0 and 1).
    let a = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    let b = a;
    let mut v = [0i8; 16];
    let mask = _mm_cmpistrm::<0x08>(a, b);
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, mask);
    assert_eq!(&v[..2], &[-1i8, -1], "equal operands: full mask (0xff, 0xff)");
    assert_eq!(&v[2..], &[0i8; 14], "unused mask bits clear");

    // Differing at index 2 clears mask bit 2 (0xfffb -> bytes 0xfb, 0xff).
    let b2 = _mm_setr_epi8(1, 2, 9, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    let mask = _mm_cmpistrm::<0x08>(a, b2);
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, mask);
    assert_eq!(&v[..2], &[-5i8, -1], "bit 2 cleared on mismatch (0xfb, 0xff)");

    // Flag variants of the unsigned family (same mappings as above).
    assert_eq!(_mm_cmpistrz::<0x08>(a, b), 0, "no null in b");
    assert_eq!(_mm_cmpistrc::<0x08>(a, b), 1, "mask non-zero");
    assert_eq!(_mm_cmpistrs::<0x08>(a, b), 0, "no null in a");
    assert_eq!(_mm_cmpistro::<0x08>(a, b), 1, "mask bit 0 set");
    assert_eq!(_mm_cmpistra::<0x08>(a, b), 0, "mask not zero");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("sse4.2") {
            check_signed_variants();
            check_unsigned_variants();
        }
    }
    println!("pcmpestri ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("pcmpestri ok (skipped: not x86_64)");
}