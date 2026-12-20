// Regression test for AMD SSE4a extract/insert quadword lowering in
// rustc_codegen_cranelift (Project Ferrum, backlog B17, batch sse4a):
//   llvm.x86.sse4a.{extrq,insertq}
//
// Semantics (AMD APM vol.3 + hardware verification, see Project Ferrum
// documentation/sse4a-semantica.md):
// - extrq(x, control) extracts a bit range from the low quadword of x; the
//   control operand encodes length in bits[5:0] and index in bits[13:8]; a
//   length of zero means 64; the extracted bits land in the low bits of the
//   low quadword and the rest of that quadword is cleared;
// - insertq(x, y) inserts the low bits of y into x at the index given by the
//   control field in the high part of y.
//
// The upper quadword of the result is architecturally undefined, so the
// asserts below check the low quadword only. The register-control forms are
// lowered as the two-operand hardware instruction (extrq/insertq xmm0,
// xmm1), bit-identical to the LLVM backend. The immediate forms
// (extrqi/insertqi) have no assembler mnemonic and are deferred.
//
// The test is skipped when the CPU does not expose SSE4a.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4a")]
unsafe fn check_sse4a() {
    // low quadword of x = 0x1122334455667788.
    let x = _mm_set_epi64x(0xDEAD_BEEF_CAFE_BABEu64 as i64, 0x1122_3344_5566_7788u64 as i64);

    // extrq: length 16, index 0 -> low 16 bits of x = 0x7788.
    let control = _mm_set_epi64x(0, 0x10); // bits[5:0]=16 (len), bits[13:8]=0 (index)
    let r = _mm_extract_si64(x, control);
    let mut v = [0i64; 2];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0] as u64, 0x7788, "extrq length 16 index 0");

    // extrq: length 8, index 8 -> bits[15:8] of x = 0x77.
    let control = _mm_set_epi64x(0, 0x0808); // bits[5:0]=8 (len), bits[13:8]=8 (index)
    let r = _mm_extract_si64(x, control);
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0] as u64, 0x77, "extrq length 8 index 8");

    // insertq: index 0, length 16, value 0x00FF -> replaces low 16 bits of x.
    let y = _mm_set_epi64x(0x10, 0x00FF); // high=control (len 16, index 0), low=value
    let r = _mm_insert_si64(x, y);
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(
        v[0] as u64,
        0x1122_3344_5566_00FF,
        "insertq index 0 length 16"
    );
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("sse4a") {
            check_sse4a();
        }
    }
    println!("sse4a ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("sse4a ok (skipped: not x86_64)");
}
