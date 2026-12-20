// Regression test for the AVX2 batch lowering in rustc_codegen_cranelift
// (Project Ferrum, lote avx2): llvm.x86.avx2.mpsadbw and
// llvm.x86.avx2.permps, the last two non-VNNI intrinsics of the avx2
// family. Full write-up in Project Ferrum
// documentation/avx2-lote-semantica.md.
//
// Semantics (Intel SDM + LLVM oracle + hardware verification):
// - VMPSADBW 256-bit is lane-wise, but the VEX.256 form takes the
//   offset bits from different positions per lane: the lower lane uses
//   imm8[2:0] and the upper lane uses imm8[5:3] (bits [7:6] ignored).
//   Verified by differential with random data, grouping results by
//   offset. The GAS in this environment rejects `vmpsadbw` (even in the
//   ymm form), so each half lowers to the legacy `mpsadbw` with its own
//   3-bit offset (D-010 split);
// - VPERMPS is ymm-only and INTER-lane: dst[i] = src[idx[i] & 7] over
//   the eight dwords (negative indices wrap in two's complement). The
//   backend emulates it with scalar loads/stores;
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/avx2-test). The sections are skipped when
// the CPU does not expose the required feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn check_mpsadbw() {
    // Pattern with period 16 against all-ones: the lower lane (offset 5)
    // and the upper lane (offset 2) differ, which confirms the per-lane
    // offset semantics of the VEX.256 form.
    let mut seq = [0i8; 32];
    for i in 0..32 {
        seq[i] = (i % 16) as i8;
    }
    let a = _mm256_loadu_si256(seq.as_ptr() as *const _);
    let ones = _mm256_set1_epi8(1);

    let r15 = _mm256_mpsadbw_epu8::<0x15>(a, ones);
    let mut v15 = [0i16; 16];
    _mm256_storeu_si256(v15.as_mut_ptr() as *mut _, r15);
    assert_eq!(
        v15,
        [18, 22, 26, 30, 34, 38, 42, 46, 4, 6, 10, 14, 18, 22, 26, 30],
        "mpsadbw 0x15: per-lane offsets"
    );

    let r01 = _mm256_mpsadbw_epu8::<0x01>(a, ones);
    let mut v01 = [0i16; 16];
    _mm256_storeu_si256(v01.as_mut_ptr() as *mut _, r01);
    assert_eq!(
        v01,
        [4, 6, 10, 14, 18, 22, 26, 30, 4, 6, 10, 14, 18, 22, 26, 30],
        "mpsadbw 0x01"
    );

    // Constant array: every window is equal, so all absolute differences
    // are zero regardless of the offset (MPSADBW compares shifted
    // windows of a against b, not element-wise).
    let c = _mm256_set1_epi8(42);
    let rz = _mm256_mpsadbw_epu8::<0x15>(c, c);
    let mut vz = [0i16; 16];
    _mm256_storeu_si256(vz.as_mut_ptr() as *mut _, rz);
    assert!(
        vz.iter().all(|&w| w == 0),
        "mpsadbw(const, const, imm) == 0"
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn check_permps() {
    let d = _mm256_setr_ps(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);

    // Full reversal.
    let rev = _mm256_permutevar8x32_ps(d, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
    let mut vr = [0f32; 8];
    _mm256_storeu_ps(vr.as_mut_ptr() as *mut _, rev);
    assert_eq!(vr, [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], "permps rev");

    // High bits in the indices: only the low three bits count.
    let high = _mm256_permutevar8x32_ps(
        d,
        _mm256_setr_epi32(0x103, 0x102, 0x101, 0x100, 0x203, 0x202, 0x201, 0x200),
    );
    let mut vh = [0f32; 8];
    _mm256_storeu_ps(vh.as_mut_ptr() as *mut _, high);
    assert_eq!(vh, [4.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0], "permps high");

    // Negative indices: -i & 7 = 8 - i (two's complement modulo 8).
    let neg = _mm256_permutevar8x32_ps(d, _mm256_setr_epi32(-1, -2, -3, -4, -5, -6, -7, -8));
    let mut vn = [0f32; 8];
    _mm256_storeu_ps(vn.as_mut_ptr() as *mut _, neg);
    assert_eq!(vn, [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], "permps neg");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    if is_x86_feature_detected!("avx2") {
        unsafe {
            check_mpsadbw();
            check_permps();
        }
        println!("avx2 batch ok");
    } else {
        println!("avx2 not detected (skipped)");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("avx2 batch ok (skipped: not x86_64)");
}