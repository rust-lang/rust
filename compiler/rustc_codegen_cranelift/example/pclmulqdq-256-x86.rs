// Regression test for VPCLMULQDQ 256-bit lowering in rustc_codegen_cranelift
// (Project Ferrum, backlog B17, batch pclmulqdq.256):
//   llvm.x86.pclmulqdq.256
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/pclmulqdq-256-semantica.md): VPCLMULQDQ computes the
// carry-less product of selected quadwords in two independent 128-bit lanes,
// with the imm8 shared across lanes. rustc_codegen_cranelift lowers it by
// splitting each 256-bit operand into two 128-bit halves loaded from memory
// and applying the 128-bit pclmulqdq to each pair, which is bit-identical to
// the hardware instruction because the lanes are independent.
//
// The result is fully defined, so the asserts compare the full 256-bit
// value. The golden values were verified bit-for-bit against the LLVM
// backend (experiments/pclmulqdq-256-test).
//
// The test is skipped when the CPU does not expose VPCLMULQDQ.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "vpclmulqdq")]
unsafe fn check_pclmulqdq_256() {
    let a = _mm256_set_epi64x(
        0x0f0e_0d0c_0b0a_0908u64 as i64,
        0x0706_0504_0302_0100u64 as i64,
        0x1716_1514_1312_1110u64 as i64,
        0x1f1e_1d1c_1b1a_1918u64 as i64,
    );
    let b = _mm256_set_epi64x(
        0x8000_0000_0000_0001u64 as i64,
        0x0000_0000_0000_0002u64 as i64,
        0x0000_0000_0000_0003u64 as i64,
        0x8000_0000_0000_0004u64 as i64,
    );

    let mut v = [0u64; 4];

    // imm8 = 0x00: multiply quadword 0 of a by quadword 0 of b, per lane.
    let r = _mm256_clmulepi64_epi128::<0x00>(a, b);
    _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, r);
    assert_eq!(
        v,
        [
            0x7c78_7470_6c68_6460,
            0x0f8f_0e8e_0d8d_0c8c,
            0x0e0c_0a08_0604_0200,
            0x0000_0000_0000_0000
        ],
        "vpclmulqdq imm8=0x00 mismatch"
    );

    // imm8 = 0x11: multiply quadword 1 of a by quadword 1 of b, per lane.
    let r = _mm256_clmulepi64_epi128::<0x11>(a, b);
    _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, r);
    assert_eq!(
        v,
        [
            0x393a_3f3c_3536_3330,
            0x0000_0000_0000_0000,
            0x0f0e_0d0c_0b0a_0908,
            0x0787_0686_0585_0484
        ],
        "vpclmulqdq imm8=0x11 mismatch"
    );
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("vpclmulqdq") {
            check_pclmulqdq_256();
        }
    }
    println!("pclmulqdq-256 ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("pclmulqdq-256 ok (skipped: not x86_64)");
}
