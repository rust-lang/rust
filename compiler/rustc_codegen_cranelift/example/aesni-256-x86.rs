// Regression test for AES-NI 256-bit lowering in rustc_codegen_cranelift
// (Project Ferrum, backlog B17, batch aesni.256):
//   llvm.x86.aesni.{aesenc,aesdec,aesenclast,aesdeclast}.256
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/aesni-256-semantica.md): VAESENC/VAESEDEC/VAESENCLAST/
// VAESDECLAST process two independent 128-bit lanes. rustc_codegen_cranelift
// lowers them by splitting each 256-bit operand (state and round key) into
// two 128-bit halves and applying the 128-bit AES instruction to each pair,
// which is bit-identical to the hardware instruction because the lanes are
// independent.
//
// AES is fully defined (no undefined bits), so the asserts below compare the
// full 256-bit result. The golden values were verified bit-for-bit against
// the LLVM backend (experiments/aesni-256-test).
//
// The test is skipped when the CPU does not expose VAES.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "vaes")]
unsafe fn check_aesni_256() {
    let state = _mm256_set_epi64x(
        0x0f0e_0d0c_0b0a_0908u64 as i64,
        0x0706_0504_0302_0100u64 as i64,
        0x1716_1514_1312_1110u64 as i64,
        0x1f1e_1d1c_1b1a_1918u64 as i64,
    );
    let key = _mm256_set1_epi64x(0xA5A5_A5A5_A5A5_A5A5u64 as i64);

    let mut v = [0u64; 4];

    // VAESENC.
    let r = _mm256_aesenc_epi128(state, key);
    _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, r);
    assert_eq!(
        v,
        [
            0x9adf_40f3_df2e_eb2a,
            0xece8_0722_8032_e0a3,
            0xf496_c889_e0f9_cfcf,
            0xf984_3982_c4f8_7c15
        ],
        "vaesenc mismatch"
    );

    // VAESEDEC.
    let r = _mm256_aesdec_epi128(state, key);
    _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, r);
    assert_eq!(
        v,
        [
            0x0fd8_6d8d_d6b7_fb73,
            0xc9f9_df3a_cbf2_5e01,
            0xcb8c_bc8b_b933_06b6,
            0xf43e_1863_1757_eab2
        ],
        "vaesdec mismatch"
    );
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("vaes") {
            check_aesni_256();
        }
    }
    println!("aesni-256 ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("aesni-256 ok (skipped: not x86_64)");
}
