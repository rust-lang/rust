// Regression test for the PMULHRSW/VPMULHRSW lowering in
// rustc_codegen_cranelift:
//   llvm.x86.ssse3.pmul.hr.sw.128  (_mm_mulhrs_epi16,  SSE3, 8 lanes)
//   llvm.x86.avx2.pmul.hr.sw       (_mm256_mulhrs_epi16, AVX2, 16 lanes)
//
// Per-lane semantics (verified against hardware, see Project Ferrum
// documentation/pmulhrsw-semantica.md):
//   result = (((a as i32) * (b as i32) + 16384) >> 15) as i16
// arithmetic shift (floor), truncated to i16, WITHOUT saturation.
// The decisive edge case is (-32768, -32768) -> -32768 (not 32767).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

fn ref_pmulhrsw(a: i16, b: i16) -> i16 {
    (((a as i32) * (b as i32) + 16384) >> 15) as i16
}

#[cfg(target_arch = "x86_64")]
const CASES: &[(i16, i16)] = &[
    (-32768, -32768),
    (32767, 32767),
    (32767, -32768),
    (-32768, 32767),
    (-32768, 1),
    (1, -32768),
    (-1, -1),
    (32767, 1),
    (-32768, -1),
    (0, -32768),
    (16384, 3),
    (-16384, 3),
    (100, 300),
    (-100, -300),
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn check_sse3() {
    for &(a, b) in CASES {
        let va = _mm_set1_epi16(a);
        let vb = _mm_set1_epi16(b);
        let got = _mm_extract_epi16(_mm_mulhrs_epi16(va, vb), 0) as i16;
        assert_eq!(got, ref_pmulhrsw(a, b), "sse3 mismatch for ({a}, {b})");
    }
    // lane independence: heterogeneous vector in one shot
    let mut av = [0i16; 8];
    let mut bv = [0i16; 8];
    for i in 0..8 {
        av[i] = -32768;
        bv[i] = ((i as i16) * 3711) % 1000 - 500;
    }
    let r = _mm_mulhrs_epi16(
        _mm_loadu_si128(av.as_ptr() as *const _),
        _mm_loadu_si128(bv.as_ptr() as *const _),
    );
    let mut res = [0i16; 8];
    _mm_storeu_si128(res.as_mut_ptr() as *mut _, r);
    for i in 0..8 {
        assert_eq!(res[i], ref_pmulhrsw(av[i], bv[i]), "sse3 lane {i} mismatch");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn check_avx2() {
    for &(a, b) in CASES {
        let va = _mm256_set1_epi16(a);
        let vb = _mm256_set1_epi16(b);
        let mut res = [0i16; 16];
        _mm256_storeu_si256(res.as_mut_ptr() as *mut _, _mm256_mulhrs_epi16(va, vb));
        assert_eq!(res[0], ref_pmulhrsw(a, b), "avx2 mismatch for ({a}, {b})");
    }
    // lane independence: heterogeneous vector in one shot
    let mut av = [0i16; 16];
    let mut bv = [0i16; 16];
    for i in 0..16 {
        av[i] = -32768;
        bv[i] = ((i as i16) * 3711) % 1000 - 500;
    }
    let r = _mm256_mulhrs_epi16(
        _mm256_loadu_si256(av.as_ptr() as *const _),
        _mm256_loadu_si256(bv.as_ptr() as *const _),
    );
    let mut res = [0i16; 16];
    _mm256_storeu_si256(res.as_mut_ptr() as *mut _, r);
    for i in 0..16 {
        assert_eq!(res[i], ref_pmulhrsw(-32768, bv[i]), "avx2 lane {i} mismatch");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        assert!(is_x86_feature_detected!("ssse3"), "ssse3 required");
        unsafe {
            check_sse3();
            if is_x86_feature_detected!("avx2") {
                check_avx2();
            }
        }
    }
    println!("pmulhrsw ok");
}
