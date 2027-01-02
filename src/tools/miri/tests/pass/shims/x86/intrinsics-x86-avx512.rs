// We're testing x86 target specific features
//@only-target: x86_64 i686
//@compile-flags: -C target-feature=+avx512f,+avx512vl,+avx512bw,+avx512bitalg,+avx512vpopcntdq,+avx512vnni,+avx512vbmi,+avx512ifma
//@run-native: ignore-output

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::mem::transmute;

fn main() {
    if !is_x86_feature_detected!("avx512f") {
        // GH runners don't have this, but we still want to run this natively if
        // the machine happens to have AVX512. So we bail out dynamically.
        println!("warning: skipping avx512 tests");
        return;
    }

    assert!(is_x86_feature_detected!("avx512f"));
    assert!(is_x86_feature_detected!("avx512vl"));
    assert!(is_x86_feature_detected!("avx512bw"));
    assert!(is_x86_feature_detected!("avx512bitalg"));
    assert!(is_x86_feature_detected!("avx512vpopcntdq"));
    assert!(is_x86_feature_detected!("avx512vnni"));
    assert!(is_x86_feature_detected!("avx512vbmi"));
    assert!(is_x86_feature_detected!("avx512ifma"));

    unsafe {
        test_avx512();
        test_avx512bw();
        test_avx512bitalg();
        test_avx512vpopcntdq();
        test_avx512ternarylogic();
        test_avx512vnni();
        test_avx512vbmi();
        test_avx512_shifts();
        test_mm512_permutex2var_epi32();
        test_avx512ifma();
    }
}

#[target_feature(enable = "avx512bw")]
unsafe fn test_avx512_shifts() {
    // Test _mm512_{sll, srl, sra}v_epi64.
    let a = transmute([1u64, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, 1, 1]);
    let counts = transmute([0u64, 1, 63, 64, 65, 1 << 48, 1, 2]);
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_sllv_epi64(a, counts)),
        [1, u64::MAX << 1, 1 << 63, 0, 0, 0, 2, 4],
    );
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_srlv_epi64(a, counts)),
        [1, u64::MAX >> 1, 1, 0, 0, 0, 0, 0],
    );
    assert_eq!(
        transmute::<_, [i64; 8]>(_mm512_srav_epi64(a, counts)),
        [1, -1, -1, -1, -1, -1, 0, 0],
    );

    // Test _mm{,256}_srav_epi64.
    assert_eq!(
        transmute::<_, [i64; 4]>(_mm256_srav_epi64(
            _mm512_castsi512_si256(a),
            _mm512_castsi512_si256(counts),
        )),
        [1, -1, -1, -1],
    );
    assert_eq!(
        transmute::<_, [i64; 2]>(_mm_srav_epi64(
            _mm512_castsi512_si128(a),
            _mm512_castsi512_si128(counts),
        )),
        [1, -1],
    );

    // Test _mm512_{sll, srl, sra}v_epi32.
    #[rustfmt::skip]
    let a = transmute([
        1u32, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, 1, 1,
        0u32, 5000, 5000, 5000, 5000, 5000, 5000, 5000,
    ]);
    #[rustfmt::skip]
    let counts = transmute([
        0u32, 1, 31, 32, 33, 1 << 24, 1, 2,
        0u32, 1, 31, 32, 33, 1 << 24, 1, 2,
    ]);
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [u32; 16]>(_mm512_sllv_epi32(a, counts)),
        [
            1, u32::MAX << 1, 1 << 31, 0, 0, 0, 2, 4,
            0, 10000, 0, 0, 0, 0, 10000, 20000,
        ],
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [u32; 16]>(_mm512_srlv_epi32(a, counts)),
        [
            1, u32::MAX >> 1, 1, 0, 0, 0, 0, 0,
            0, 2500, 0, 0, 0, 0, 2500, 1250,
        ],
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [i32; 16]>(_mm512_srav_epi32(a, counts)),
        [
            1, -1, -1, -1, -1, -1, 0, 0,
            0, 2500, 0, 0, 0, 0, 2500, 1250,
        ],
    );

    // Test _mm512_{sll, srl, sra}v_epi16.
    #[rustfmt::skip]
    let a = transmute([
        1u16, u16::MAX, u16::MAX, u16::MAX, u16::MAX, u16::MAX, 1, 1,
        0u16, 5000, 5000, 5000, 5000, 5000, 5000, 5000,
        1u16, u16::MAX, u16::MAX, u16::MAX, u16::MAX, u16::MAX, 1, 1,
        0u16, 5000, 5000, 5000, 5000, 5000, 5000, 5000,
    ]);
    #[rustfmt::skip]
    let counts = transmute([
        0u16, 1, 15, 16, 17, 1 << 12, 1, 2,
        0u16, 1, 15, 16, 17, 1 << 12, 1, 2,
        0u16, 1, 15, 16, 17, 1 << 12, 1, 2,
        0u16, 1, 15, 16, 17, 1 << 12, 1, 2,
    ]);
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [u16; 32]>(_mm512_sllv_epi16(a, counts)),
        [
            1, u16::MAX << 1, 1 << 15, 0, 0, 0, 2, 4,
            0, 10000, 0, 0, 0, 0, 10000, 20000u32 as u16,
            1, u16::MAX << 1, 1 << 15, 0, 0, 0, 2, 4,
            0, 10000, 0, 0, 0, 0, 10000, 20000u32 as u16,
        ],
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [u16; 32]>(_mm512_srlv_epi16(a, counts)),
        [
            1, u16::MAX >> 1, 1, 0, 0, 0, 0, 0,
            0, 2500, 0, 0, 0, 0, 2500, 1250,
            1, u16::MAX >> 1, 1, 0, 0, 0, 0, 0,
            0, 2500, 0, 0, 0, 0, 2500, 1250,
        ],
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [i16; 32]>(_mm512_srav_epi16(a, counts)),
        [
            1, -1, -1, -1, -1, -1, 0, 0,
            0, 2500, 0, 0, 0, 0, 2500, 1250,
            1, -1, -1, -1, -1, -1, 0, 0,
            0, 2500, 0, 0, 0, 0, 2500, 1250,
        ],
    );

    // Test large (greater than u32::MAX) shift values for 64-bit arithmetic shifts.
    // Only the lowest 64bits of this matter: this is a shift by (2^48).
    let shift = _mm_set_epi64x(0, 1 << 48);
    let values = _mm_set_epi64x(-100, 100);
    assert_eq!(transmute::<_, [i64; 2]>(_mm_sra_epi64(values, shift)), [0i64, -1]);

    // Only the lowest 64 bits of this matter: this is a shift by 4.
    let shift = _mm_set_epi64x(0, 4);

    // Test _mm_sra_epi64.
    let values = _mm_set_epi64x(-32, -16);
    assert_eq!(transmute::<_, [i64; 2]>(_mm_sra_epi64(values, shift)), [-1i64, -2]);

    // Test _mm256_sra_epi64.
    let values = _mm256_setr_epi64x(-16, -32, -64, -128);
    assert_eq!(transmute::<_, [i64; 4]>(_mm256_sra_epi64(values, shift)), [-1i64, -2, -4, -8]);

    // Test _mm512_{sll, srl, sra}_epi64.
    let values = _mm512_setr_epi64(1, 2, 4, 8, 16, 32, 64, 128);
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_sll_epi64(values, shift)),
        [16u64, 32, 64, 128, 256, 512, 1024, 2048],
    );
    let values = _mm512_setr_epi64(1, 2, 4, 8, 16, 32, 64, 128);
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_srl_epi64(values, shift)),
        [0u64, 0, 0, 0, 1, 2, 4, 8],
    );
    let values = _mm512_setr_epi64(-1, -2, -4, -8, -16, -32, -64, -128);
    assert_eq!(
        transmute::<_, [i64; 8]>(_mm512_sra_epi64(values, shift)),
        [-1i64, -1, -1, -1, -1, -2, -4, -8],
    );

    // Only the lowest 64 bits of this matter: this is a shift by 2.
    let shift = _mm_set_epi64x(0, 2);

    // Test _mm512_{sll, srl, sra}_epi32
    #[rustfmt::skip]
    let values = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
    );
    assert_eq!(
        transmute::<_, [u32; 16]>(_mm512_sll_epi32(values, shift)),
        [0u32, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60],
    );
    #[rustfmt::skip]
    let values = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
    );
    assert_eq!(
        transmute::<_, [u32; 16]>(_mm512_srl_epi32(values, shift)),
        [0u32, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    );
    #[rustfmt::skip]
    let values = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7,
        -1, -2, -4, -8, -16, -32, -64, -128,
    );
    assert_eq!(
        transmute::<_, [i32; 16]>(_mm512_sra_epi32(values, shift)),
        [0i32, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -2, -4, -8, -16, -32],
    );

    // Test _mm512_{sll, srl, sra}_epi16
    #[rustfmt::skip]
    let values = _mm512_set_epi16(
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [u16; 32]>(_mm512_sll_epi16(values, shift)),
        [
            0u16, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
            64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124,
        ],
    );
    #[rustfmt::skip]
    let values = _mm512_set_epi16(
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [u16; 32]>(_mm512_srl_epi16(values, shift)),
        [
            0u16, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
        ],
    );
    #[rustfmt::skip]
    let values = _mm512_set_epi16(
        -1, -16384, -8192, -4096, -2048, -1024, -512, -256,
        15, 14, 13, 12, 11, 10, 9, 8,
        -128, -64, -32, -16, -8, -4, -2, -1,
        7, 6, 5, 4, 3, 2, 1, 0,
    );
    #[rustfmt::skip]
    assert_eq!(
        transmute::<_, [i16; 32]>(_mm512_sra_epi16(values, shift)),
        [
            0i16, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -2, -4, -8, -16, -32,
            2i16, 2, 2, 2, 3, 3, 3, 3, -64, -128, -256, -512, -1024, -2048, -4096, -1,
        ],
    );
}

#[target_feature(enable = "avx512f")]
unsafe fn test_mm512_permutex2var_epi32() {
    let a = transmute([0i32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let b = transmute([16i32, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]);
    let indices = transmute([0i32, 15, 16, 31, 32, 47, 48, 63, -1, i32::MIN, 17, 2, 30, 13, 29, 4]);
    assert_eq!(
        transmute::<_, [i32; 16]>(_mm512_permutex2var_epi32(a, indices, b)),
        [0, 15, 16, 31, 0, 15, 16, 31, 31, 0, 17, 2, 30, 13, 29, 4],
    );
}

#[target_feature(enable = "avx512ifma")]
unsafe fn test_avx512ifma() {
    const M: u64 = (1 << 52) - 1;
    let accumulator =
        transmute([0u64, 0, 0, u64::MAX, u64::MAX, 1 << 63, 0xabc0_0000_0000_0000, 7]);
    let a = transmute([M, M, 1 << 52, M, 1, M, u64::MAX, 0]);
    let b = transmute([M, 1 << 51, u64::MAX, M, M, M, u64::MAX, u64::MAX]);
    // In lane 3, a[3] * b[3] = M * M = (M - 1) * 2^52 + 1.
    // The product's low 52 bits are 1, and its high 52 bits are M - 1.
    // Adding to accumulator[3] = u64::MAX, both overflow:
    // _mm512_madd52lo_epu64(...)[3] = (u64::MAX + 1) mod 2^64 = 0.
    // _mm512_madd52hi_epu64(...)[3] = (u64::MAX + (M - 1)) mod 2^64 = M - 2.
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_madd52lo_epu64(accumulator, a, b)),
        [1, 1 << 51, 0, 0, M - 1, (1 << 63) + 1, 0xabc0_0000_0000_0001, 7],
    );
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_madd52hi_epu64(accumulator, a, b)),
        [M - 1, (1 << 51) - 1, 0, M - 2, u64::MAX, (1 << 63) + M - 1, 0xabcf_ffff_ffff_fffe, 7],
    );
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_mask_madd52lo_epu64(accumulator, 0x55, a, b)),
        [1, 0, 0, u64::MAX, M - 1, 1 << 63, 0xabc0_0000_0000_0001, 7],
    );
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_maskz_madd52hi_epu64(0x55, accumulator, a, b)),
        [M - 1, 0, 0, 0, u64::MAX, 0, 0xabcf_ffff_ffff_fffe, 0],
    );

    let accumulator = transmute([0x0a00_0000_0000, u64::MAX, 0, 7, 0, 0, u64::MAX, 1 << 63]);
    let a =
        transmute([0x0b00_0000_0004, M, 0xfff0_0000_0000_0003, 1, M, 0, 2, 0x0008_0000_0000_0001]);
    let b =
        transmute([0x0c00_0000_0003, M, 1, 0xfff0_0000_0000_0003, M, 0, 3, 0x0008_0000_0000_0007]);
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_madd52lo_epu64(accumulator, a, b)),
        [0x5b00_0000_000c, 0, 3, 10, 1, 0, 5, 0x8000_0000_0000_0007],
    );
    assert_eq!(
        transmute::<_, [u64; 8]>(_mm512_madd52hi_epu64(accumulator, a, b)),
        [0x0a08_4000_0000, M - 2, 0, 7, M - 1, 0, u64::MAX, 0x8004_0000_0000_0004],
    );
}

#[target_feature(enable = "avx512bw")]
unsafe fn test_avx512() {
    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_sad_epu8() {
        let a = _mm512_set_epi8(
            71, 70, 69, 68, 67, 66, 65, 64, //
            55, 54, 53, 52, 51, 50, 49, 48, //
            47, 46, 45, 44, 43, 42, 41, 40, //
            39, 38, 37, 36, 35, 34, 33, 32, //
            31, 30, 29, 28, 27, 26, 25, 24, //
            23, 22, 21, 20, 19, 18, 17, 16, //
            15, 14, 13, 12, 11, 10, 9, 8, //
            7, 6, 5, 4, 3, 2, 1, 0, //
        );

        //  `d` is the absolute difference with the corresponding row in `a`.
        let b = _mm512_set_epi8(
            63, 62, 61, 60, 59, 58, 57, 56, // lane 7 (d = 8)
            62, 61, 60, 59, 58, 57, 56, 55, // lane 6 (d = 7)
            53, 52, 51, 50, 49, 48, 47, 46, // lane 5 (d = 6)
            44, 43, 42, 41, 40, 39, 38, 37, // lane 4 (d = 5)
            35, 34, 33, 32, 31, 30, 29, 28, // lane 3 (d = 4)
            26, 25, 24, 23, 22, 21, 20, 19, // lane 2 (d = 3)
            17, 16, 15, 14, 13, 12, 11, 10, // lane 1 (d = 2)
            8, 7, 6, 5, 4, 3, 2, 1, // lane 0 (d = 1)
        );

        let r = _mm512_sad_epu8(a, b);
        let e = _mm512_set_epi64(64, 56, 48, 40, 32, 24, 16, 8);

        assert_eq_m512i(r, e);
    }
    test_mm512_sad_epu8();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_maddubs_epi16() {
        // `a` is interpreted as `u8x16`, but `_mm512_set_epi8` expects `i8`, so we have to cast.
        #[rustfmt::skip]
        let a = _mm512_set_epi8(
            255u8 as i8, 255u8 as i8,  60,  50, 100, 100, 255u8 as i8, 200u8 as i8,
            255u8 as i8, 200u8 as i8, 200u8 as i8, 100,  60,  50,  20,  10,

            255u8 as i8, 255u8 as i8,  60,  50, 100, 100, 255u8 as i8, 200u8 as i8,
            255u8 as i8, 200u8 as i8, 200u8 as i8, 100,  60,  50,  20,  10,

            255u8 as i8, 255u8 as i8,  60,  50, 100, 100, 255u8 as i8, 200u8 as i8,
            255u8 as i8, 200u8 as i8, 200u8 as i8, 100,  60,  50,  20,  10,

            255u8 as i8, 255u8 as i8,  60,  50, 100, 100, 255u8 as i8, 200u8 as i8,
            255u8 as i8, 200u8 as i8, 200u8 as i8, 100,  60,  50,  20,  10,
        );

        let b = _mm512_set_epi8(
            64, 64, -2, 1, 100, 100, -128, -128, //
            127, 127, -1, 1, 2, 2, 1, 1, //
            64, 64, -2, 1, 100, 100, -128, -128, //
            127, 127, -1, 1, 2, 2, 1, 1, //
            64, 64, -2, 1, 100, 100, -128, -128, //
            127, 127, -1, 1, 2, 2, 1, 1, //
            64, 64, -2, 1, 100, 100, -128, -128, //
            127, 127, -1, 1, 2, 2, 1, 1, //
        );

        let r = _mm512_maddubs_epi16(a, b);

        let e = _mm512_set_epi16(
            32640, -70, 20000, -32768, 32767, -100, 220, 30, //
            32640, -70, 20000, -32768, 32767, -100, 220, 30, //
            32640, -70, 20000, -32768, 32767, -100, 220, 30, //
            32640, -70, 20000, -32768, 32767, -100, 220, 30, //
        );

        assert_eq_m512i(r, e);
    }
    test_mm512_maddubs_epi16();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_madd_epi16() {
        // Input pairs
        //
        // - `i16::MIN * i16::MIN + i16::MIN * i16::MIN`: the 32-bit addition overflows
        // - `i16::MAX * i16::MAX + i16::MAX * i16::MAX`: check that widening happens before
        // arithmetic
        // - `i16::MIN * i16::MAX + i16::MAX * i16::MIN`: check that large negative values are
        // handled correctly
        // - `3 * 1 + 4 * 2`: A sanity check, the result should be 14.

        #[rustfmt::skip]
        let a = _mm512_set_epi16(
            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MIN, i16::MAX,
            3, 1,

            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MIN, i16::MAX,
            3, 1,

            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MIN, i16::MAX,
            3, 1,

            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MIN, i16::MAX,
            3, 1,
        );

        #[rustfmt::skip]
        let b = _mm512_set_epi16(
            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MAX, i16::MIN,
            4, 2,

            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MAX, i16::MIN,
            4, 2,

            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MAX, i16::MIN,
            4, 2,

            i16::MIN, i16::MIN,
            i16::MAX, i16::MAX,
            i16::MAX, i16::MIN,
            4, 2,
        );

        let r = _mm512_madd_epi16(a, b);

        #[rustfmt::skip]
        let e = _mm512_set_epi32(
            i32::MIN, 2_147_352_578, -2_147_418_112, 14,
            i32::MIN, 2_147_352_578, -2_147_418_112, 14,
            i32::MIN, 2_147_352_578, -2_147_418_112, 14,
            i32::MIN, 2_147_352_578, -2_147_418_112, 14,
        );

        assert_eq_m512i(r, e);
    }
    test_mm512_madd_epi16();

    #[target_feature(enable = "avx512f")]
    unsafe fn test_mm512_permutexvar_epi32() {
        let a = _mm512_set_epi32(
            15, 14, 13, 12, //
            11, 10, 9, 8, //
            7, 6, 5, 4, //
            3, 2, 1, 0, //
        );

        let idx_identity = _mm512_set_epi32(
            15, 14, 13, 12, //
            11, 10, 9, 8, //
            7, 6, 5, 4, //
            3, 2, 1, 0, //
        );
        let r_id = _mm512_permutexvar_epi32(idx_identity, a);
        assert_eq_m512i(r_id, a);

        // Test some out-of-bounds indices.
        let edge_cases = _mm512_set_epi32(
            0,
            -1,
            -128,
            i32::MIN,
            15,
            16,
            128,
            i32::MAX,
            0,
            -1,
            -128,
            i32::MIN,
            15,
            16,
            128,
            i32::MAX,
        );

        let r = _mm512_permutexvar_epi32(edge_cases, a);

        let e = _mm512_set_epi32(0, 15, 0, 0, 15, 0, 0, 15, 0, 15, 0, 0, 15, 0, 0, 15);

        assert_eq_m512i(r, e);
    }
    test_mm512_permutexvar_epi32();

    #[target_feature(enable = "avx512f")]
    unsafe fn test_mm512_permutexvar_epi64() {
        let a = _mm512_setr_epi64(100, 200, 300, 400, 500, 600, 700, 800);

        // Mirrors stdarch's basic sanity check.
        let idx = _mm512_set1_epi64(1);
        let r = _mm512_permutexvar_epi64(idx, a);
        let e = _mm512_set1_epi64(200);
        assert_eq_m512i(r, e);

        // This must permute across the full 512-bit register, not within 128-bit lanes.
        let idx = _mm512_setr_epi64(7, 0, 5, 2, 6, 1, 4, 3);
        let r = _mm512_permutexvar_epi64(idx, a);
        let e = _mm512_setr_epi64(800, 100, 600, 300, 700, 200, 500, 400);
        assert_eq_m512i(r, e);

        // Only the low 3 bits of each 64-bit index are used.
        let idx = _mm512_setr_epi64(8, 15, -1, i64::MIN, 0, 1, 2, 3);
        let r = _mm512_permutexvar_epi64(idx, a);
        let e = _mm512_setr_epi64(100, 800, 800, 100, 100, 200, 300, 400);
        assert_eq_m512i(r, e);
    }
    test_mm512_permutexvar_epi64();

    #[target_feature(enable = "avx512f")]
    unsafe fn test_mm512_permutex2var_epi64() {
        // a[i] = (i+1) * 10, b[i] = (i+1) * 100.
        let a = _mm512_set_epi64(80, 70, 60, 50, 40, 30, 20, 10);
        let b = _mm512_set_epi64(800, 700, 600, 500, 400, 300, 200, 100);

        // All from `a`: identity (bit 3 clear).
        let idx = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        assert_eq_m512i(_mm512_permutex2var_epi64(a, idx, b), a);

        // All from `b` (bit 3 set).
        let idx = _mm512_set_epi64(15, 14, 13, 12, 11, 10, 9, 8);
        assert_eq_m512i(_mm512_permutex2var_epi64(a, idx, b), b);

        // Interleave: even elements from `a`, odd from `b`.
        let idx = _mm512_set_epi64(15, 6, 13, 4, 11, 2, 9, 0);
        let e = _mm512_set_epi64(800, 70, 600, 50, 400, 30, 200, 10);
        assert_eq_m512i(_mm512_permutex2var_epi64(a, idx, b), e);

        // Only the low 4 bits of each index are used: bits [2:0] pick the lane,
        // bit 3 selects between `a` and `b`.
        let idx = _mm512_set_epi64(0, -1, -128, i64::MIN, 15, 8, 128, i64::MAX);
        let e = _mm512_set_epi64(10, 800, 10, 10, 800, 100, 10, 800);
        assert_eq_m512i(_mm512_permutex2var_epi64(a, idx, b), e);
    }
    test_mm512_permutex2var_epi64();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_shuffle_epi8() {
        #[rustfmt::skip]
        let a = _mm512_set_epi8(0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63);
        #[rustfmt::skip]
        let b = _mm512_set_epi8(-1, 127, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                -1, 127, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                -1, 127, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                -1, 127, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
        let r = _mm512_shuffle_epi8(a, b);
        // `_mm512_set_epi8` sets the bytes in inverse order (?!?), so the indices in `b` seem to
        // index from the *back* of the corresponding 16-byte block in `a`.
        #[rustfmt::skip]
        let e = _mm512_set_epi8(0, 0, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
                                0, 16, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
                                0, 32, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46,
                                0, 48, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62);
        assert_eq_m512i(r, e);
    }
    test_mm512_shuffle_epi8();
}

// Some of the constants in the tests below are just bit patterns. They should not
// be interpreted as integers; signedness does not make sense for them, but
// __mXXXi happens to be defined in terms of signed integers.
#[allow(overflowing_literals)]
#[target_feature(enable = "avx512bitalg,avx512f,avx512vl")]
unsafe fn test_avx512bitalg() {
    // Mostly copied from library/stdarch/crates/core_arch/src/x86/avx512bitalg.rs

    #[target_feature(enable = "avx512bitalg,avx512f")]
    unsafe fn test_mm512_popcnt_epi16() {
        let test_data = _mm512_set_epi16(
            0, 1, 3, 7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, 0x1_FF, 0x3_FF, 0x7_FF, 0xF_FF, 0x1F_FF,
            0x3F_FF, 0x7F_FF, 0xFF_FF, -1, -100, 255, 256, 2, 4, 8, 16, 32, 64, 128, 256, 512,
            1024, 2048,
        );
        let actual_result = _mm512_popcnt_epi16(test_data);
        let reference_result = _mm512_set_epi16(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 12, 8, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1,
        );
        assert_eq_m512i(actual_result, reference_result);
    }
    test_mm512_popcnt_epi16();

    #[target_feature(enable = "avx512bitalg,avx512f,avx512vl")]
    unsafe fn test_mm256_popcnt_epi16() {
        let test_data = _mm256_set_epi16(
            0, 1, 3, 7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, 0x1_FF, 0x3_FF, 0x7_FF, 0xF_FF, 0x1F_FF,
            0x3F_FF, 0x7F_FF,
        );
        let actual_result = _mm256_popcnt_epi16(test_data);
        let reference_result =
            _mm256_set_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        assert_eq_m256i(actual_result, reference_result);
    }
    test_mm256_popcnt_epi16();

    #[target_feature(enable = "avx512bitalg,avx512f,avx512vl")]
    unsafe fn test_mm_popcnt_epi16() {
        let test_data = _mm_set_epi16(0, 1, 3, 7, 0xF, 0x1F, 0x3F, 0x7F);
        let actual_result = _mm_popcnt_epi16(test_data);
        let reference_result = _mm_set_epi16(0, 1, 2, 3, 4, 5, 6, 7);
        assert_eq_m128i(actual_result, reference_result);
    }
    test_mm_popcnt_epi16();

    #[target_feature(enable = "avx512bitalg,avx512f")]
    unsafe fn test_mm512_popcnt_epi8() {
        let test_data = _mm512_set_epi8(
            0, 1, 3, 7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, -1, 2, 4, 8, 16, 32, 64, 128, 171, 206, 100,
            217, 109, 253, 190, 177, 254, 179, 215, 230, 68, 201, 172, 183, 154, 84, 56, 227, 189,
            140, 35, 117, 219, 169, 226, 170, 13, 22, 159, 251, 73, 121, 143, 145, 85, 91, 137, 90,
            225, 21, 249, 211, 155, 228, 70,
        );
        let actual_result = _mm512_popcnt_epi8(test_data);
        let reference_result = _mm512_set_epi8(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 1, 1, 1, 1, 1, 1, 1, 5, 5, 3, 5, 5, 7, 6, 4, 7, 5, 6, 5,
            2, 4, 4, 6, 4, 3, 3, 5, 6, 3, 3, 5, 6, 4, 4, 4, 3, 3, 6, 7, 3, 5, 5, 3, 4, 5, 3, 4, 4,
            3, 6, 5, 5, 4, 3,
        );
        assert_eq_m512i(actual_result, reference_result);
    }
    test_mm512_popcnt_epi8();

    #[target_feature(enable = "avx512bitalg,avx512f,avx512vl")]
    unsafe fn test_mm256_popcnt_epi8() {
        let test_data = _mm256_set_epi8(
            0, 1, 3, 7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, -1, 2, 4, 8, 16, 32, 64, 128, 171, 206, 100,
            217, 109, 253, 190, 177, 254, 179, 215, 230, 68, 201, 172,
        );
        let actual_result = _mm256_popcnt_epi8(test_data);
        let reference_result = _mm256_set_epi8(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 1, 1, 1, 1, 1, 1, 1, 5, 5, 3, 5, 5, 7, 6, 4, 7, 5, 6, 5,
            2, 4, 4,
        );
        assert_eq_m256i(actual_result, reference_result);
    }
    test_mm256_popcnt_epi8();

    #[target_feature(enable = "avx512bitalg,avx512f,avx512vl")]
    unsafe fn test_mm_popcnt_epi8() {
        let test_data =
            _mm_set_epi8(0, 1, 3, 7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF, -1, 2, 4, 8, 16, 32, 64);
        let actual_result = _mm_popcnt_epi8(test_data);
        let reference_result = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 1, 1, 1, 1, 1, 1);
        assert_eq_m128i(actual_result, reference_result);
    }
    test_mm_popcnt_epi8();
}

#[target_feature(enable = "avx512vpopcntdq,avx512f,avx512vl")]
unsafe fn test_avx512vpopcntdq() {
    // Mostly copied from library/stdarch/crates/core_arch/src/x86/avx512vpopcntdq.rs

    #[target_feature(enable = "avx512vpopcntdq,avx512f")]
    unsafe fn test_mm512_popcnt_epi32() {
        let test_data = _mm512_set_epi32(
            0,
            1,
            -1,
            2,
            7,
            0xFF_FE,
            0x7F_FF_FF_FF,
            -100,
            0x40_00_00_00,
            103,
            371,
            552,
            432_948,
            818_826_998,
            255,
            256,
        );
        let actual_result = _mm512_popcnt_epi32(test_data);
        let reference_result =
            _mm512_set_epi32(0, 1, 32, 1, 3, 15, 31, 28, 1, 5, 6, 3, 10, 17, 8, 1);
        assert_eq_m512i(actual_result, reference_result);
    }
    test_mm512_popcnt_epi32();

    #[target_feature(enable = "avx512vpopcntdq,avx512f,avx512vl")]
    unsafe fn test_mm256_popcnt_epi32() {
        let test_data = _mm256_set_epi32(0, 1, -1, 2, 7, 0xFF_FE, 0x7F_FF_FF_FF, -100);
        let actual_result = _mm256_popcnt_epi32(test_data);
        let reference_result = _mm256_set_epi32(0, 1, 32, 1, 3, 15, 31, 28);
        assert_eq_m256i(actual_result, reference_result);
    }
    test_mm256_popcnt_epi32();

    #[target_feature(enable = "avx512vpopcntdq,avx512f,avx512vl")]
    unsafe fn test_mm_popcnt_epi32() {
        let test_data = _mm_set_epi32(0, 1, -1, -100);
        let actual_result = _mm_popcnt_epi32(test_data);
        let reference_result = _mm_set_epi32(0, 1, 32, 28);
        assert_eq_m128i(actual_result, reference_result);
    }
    test_mm_popcnt_epi32();

    #[target_feature(enable = "avx512vpopcntdq,avx512f")]
    unsafe fn test_mm512_popcnt_epi64() {
        let test_data = _mm512_set_epi64(0, 1, -1, 2, 7, 0xFF_FE, 0x7F_FF_FF_FF_FF_FF_FF_FF, -100);
        let actual_result = _mm512_popcnt_epi64(test_data);
        let reference_result = _mm512_set_epi64(0, 1, 64, 1, 3, 15, 63, 60);
        assert_eq_m512i(actual_result, reference_result);
    }
    test_mm512_popcnt_epi64();

    #[target_feature(enable = "avx512vpopcntdq,avx512vl")]
    unsafe fn test_mm256_popcnt_epi64() {
        let test_data = _mm256_set_epi64x(0, 1, -1, -100);
        let actual_result = _mm256_popcnt_epi64(test_data);
        let reference_result = _mm256_set_epi64x(0, 1, 64, 60);
        assert_eq_m256i(actual_result, reference_result);
    }
    test_mm256_popcnt_epi64();

    #[target_feature(enable = "avx512vpopcntdq,avx512vl")]
    unsafe fn test_mm_popcnt_epi64() {
        let test_data = _mm_set_epi64x(0, 1);
        let actual_result = _mm_popcnt_epi64(test_data);
        let reference_result = _mm_set_epi64x(0, 1);
        assert_eq_m128i(actual_result, reference_result);
        let test_data = _mm_set_epi64x(-1, -100);
        let actual_result = _mm_popcnt_epi64(test_data);
        let reference_result = _mm_set_epi64x(64, 60);
        assert_eq_m128i(actual_result, reference_result);
    }
    test_mm_popcnt_epi64();
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn test_avx512ternarylogic() {
    #[target_feature(enable = "avx512f")]
    unsafe fn test_mm512_ternarylogic_epi32() {
        let a = _mm512_set4_epi32(0b100, 0b110, 0b001, 0b101);
        let b = _mm512_set4_epi32(0b010, 0b011, 0b001, 0b110);
        let c = _mm512_set4_epi32(0b001, 0b000, 0b001, 0b111);

        // Identity of A.
        let r = _mm512_ternarylogic_epi32::<0b1111_0000>(a, b, c);
        assert_eq_m512i(r, a);

        // Bitwise xor.
        let r = _mm512_ternarylogic_epi32::<0b10010110>(a, b, c);
        let e = _mm512_set4_epi32(0b111, 0b101, 0b001, 0b100);
        assert_eq_m512i(r, e);

        // Majority (2 or more bits set).
        let r = _mm512_ternarylogic_epi32::<0b1110_1000>(a, b, c);
        let e = _mm512_set4_epi32(0b000, 0b010, 0b001, 0b111);
        assert_eq_m512i(r, e);
    }
    test_mm512_ternarylogic_epi32();

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn test_mm256_ternarylogic_epi32() {
        let _mm256_set4_epi32 = |a, b, c, d| _mm256_setr_epi32(a, b, c, d, a, b, c, d);

        let a = _mm256_set4_epi32(0b100, 0b110, 0b001, 0b101);
        let b = _mm256_set4_epi32(0b010, 0b011, 0b001, 0b110);
        let c = _mm256_set4_epi32(0b001, 0b000, 0b001, 0b111);

        // Identity of A.
        let r = _mm256_ternarylogic_epi32::<0b1111_0000>(a, b, c);
        assert_eq_m256i(r, a);

        // Bitwise xor.
        let r = _mm256_ternarylogic_epi32::<0b10010110>(a, b, c);
        let e = _mm256_set4_epi32(0b111, 0b101, 0b001, 0b100);
        assert_eq_m256i(r, e);

        // Majority (2 or more bits set).
        let r = _mm256_ternarylogic_epi32::<0b1110_1000>(a, b, c);
        let e = _mm256_set4_epi32(0b000, 0b010, 0b001, 0b111);
        assert_eq_m256i(r, e);
    }
    test_mm256_ternarylogic_epi32();

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn test_mm_ternarylogic_epi32() {
        let a = _mm_setr_epi32(0b100, 0b110, 0b001, 0b101);
        let b = _mm_setr_epi32(0b010, 0b011, 0b001, 0b110);
        let c = _mm_setr_epi32(0b001, 0b000, 0b001, 0b111);

        // Identity of A.
        let r = _mm_ternarylogic_epi32::<0b1111_0000>(a, b, c);
        assert_eq_m128i(r, a);

        // Bitwise xor.
        let r = _mm_ternarylogic_epi32::<0b10010110>(a, b, c);
        let e = _mm_setr_epi32(0b111, 0b101, 0b001, 0b100);
        assert_eq_m128i(r, e);

        // Majority (2 or more bits set).
        let r = _mm_ternarylogic_epi32::<0b1110_1000>(a, b, c);
        let e = _mm_setr_epi32(0b000, 0b010, 0b001, 0b111);
        assert_eq_m128i(r, e);
    }
    test_mm_ternarylogic_epi32();

    #[target_feature(enable = "avx512f")]
    unsafe fn test_mm512_ternarylogic_epi64() {
        let a = _mm512_set4_epi64(0b100, 0b110, 0b001, 0b101);
        let b = _mm512_set4_epi64(0b010, 0b011, 0b001, 0b110);
        let c = _mm512_set4_epi64(0b001, 0b000, 0b001, 0b111);

        // Identity of A.
        let r = _mm512_ternarylogic_epi64::<0b1111_0000>(a, b, c);
        assert_eq_m512i(r, a);

        // Bitwise xor.
        let r = _mm512_ternarylogic_epi64::<0b10010110>(a, b, c);
        let e = _mm512_set4_epi64(0b111, 0b101, 0b001, 0b100);
        assert_eq_m512i(r, e);

        // Majority (2 or more bits set).
        let r = _mm512_ternarylogic_epi64::<0b1110_1000>(a, b, c);
        let e = _mm512_set4_epi64(0b000, 0b010, 0b001, 0b111);
        assert_eq_m512i(r, e);

        // Every bit of every lane: with these inputs, bit `i` indexes the table with
        // `i % 8`, so the result is the table repeated in every byte.
        let a = _mm512_set1_epi64(0xF0F0_F0F0_F0F0_F0F0_u64 as i64);
        let b = _mm512_set1_epi64(0xCCCC_CCCC_CCCC_CCCC_u64 as i64);
        let c = _mm512_set1_epi64(0xAAAA_AAAA_AAAA_AAAA_u64 as i64);
        let r = _mm512_ternarylogic_epi64::<0x6C>(a, b, c);
        assert_eq_m512i(r, _mm512_set1_epi64(0x6C6C_6C6C_6C6C_6C6C));
    }
    test_mm512_ternarylogic_epi64();

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn test_mm256_ternarylogic_epi64() {
        let a = _mm256_setr_epi64x(0b100, 0b110, 0b001, 0b101);
        let b = _mm256_setr_epi64x(0b010, 0b011, 0b001, 0b110);
        let c = _mm256_setr_epi64x(0b001, 0b000, 0b001, 0b111);

        // Identity of A.
        let r = _mm256_ternarylogic_epi64::<0b1111_0000>(a, b, c);
        assert_eq_m256i(r, a);

        // Bitwise xor.
        let r = _mm256_ternarylogic_epi64::<0b10010110>(a, b, c);
        let e = _mm256_setr_epi64x(0b111, 0b101, 0b001, 0b100);
        assert_eq_m256i(r, e);

        // Majority (2 or more bits set).
        let r = _mm256_ternarylogic_epi64::<0b1110_1000>(a, b, c);
        let e = _mm256_setr_epi64x(0b000, 0b010, 0b001, 0b111);
        assert_eq_m256i(r, e);
    }
    test_mm256_ternarylogic_epi64();

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn test_mm_ternarylogic_epi64() {
        let a = _mm_set_epi64x(0b100, 0b110);
        let b = _mm_set_epi64x(0b010, 0b011);
        let c = _mm_set_epi64x(0b001, 0b000);

        // Identity of A.
        let r = _mm_ternarylogic_epi64::<0b1111_0000>(a, b, c);
        assert_eq_m128i(r, a);

        // Bitwise xor.
        let r = _mm_ternarylogic_epi64::<0b10010110>(a, b, c);
        let e = _mm_set_epi64x(0b111, 0b101);
        assert_eq_m128i(r, e);

        // Majority (2 or more bits set).
        let r = _mm_ternarylogic_epi64::<0b1110_1000>(a, b, c);
        let e = _mm_set_epi64x(0b000, 0b010);
        assert_eq_m128i(r, e);
    }
    test_mm_ternarylogic_epi64();
}

#[target_feature(enable = "avx512vnni")]
unsafe fn test_avx512vnni() {
    #[target_feature(enable = "avx512vnni")]
    unsafe fn test_mm512_dpbusd_epi32() {
        const SRC: [i32; 16] = [
            1,
            // Test that addition with the `src` element uses wrapping arithmetic.
            i32::MAX,
            i32::MIN,
            0,
            0,
            7,
            12345,
            -9876,
            0x01020304,
            -1,
            42,
            0,
            1_000_000_000,
            -1_000_000_000,
            17,
            -17,
        ];

        // The `A` array must be interpreted as a sequence of unsigned 8-bit integers. Setting
        // the high bit of a byte tests that this is implemented correctly.
        const A: [i32; 16] = [
            0x01010101,
            i32::from_le_bytes([1; 4]),
            i32::from_le_bytes([1; 4]),
            i32::from_le_bytes([u8::MAX; 4]),
            i32::from_le_bytes([u8::MAX; 4]),
            0x02_80_01_FF,
            0x00_FF_00_FF,
            0x7F_80_FF_01,
            0x10_20_30_40,
            0xDE_AD_BE_EFu32 as i32,
            0x00_00_00_FF,
            0x12_34_56_78,
            0xFF_00_FF_00u32 as i32,
            0x01_02_03_04,
            0xAA_55_AA_55u32 as i32,
            0x11_22_33_44,
        ];

        // The `B` array must be interpreted as a sequence of signed 8-bit integers. Setting
        // the high bit of a byte tests that this is implemented correctly.
        const B: [i32; 16] = [
            0x01010101,
            i32::from_le_bytes([1; 4]),
            i32::from_le_bytes([(-1i8).cast_unsigned(); 4]),
            i32::from_le_bytes([i8::MAX.cast_unsigned(); 4]),
            i32::from_le_bytes([i8::MIN.cast_unsigned(); 4]),
            0xFF_01_80_7Fu32 as i32,
            0x01_FF_01_FF,
            0x80_7F_00_FFu32 as i32,
            0x7F_01_FF_80u32 as i32,
            0x01_02_03_04,
            0xFF_FF_FF_FFu32 as i32,
            0x80_00_7F_FFu32 as i32,
            0x7F_80_7F_80u32 as i32,
            0x40_C0_20_E0u32 as i32,
            0x00_01_02_03,
            0x7F_7E_80_81u32 as i32,
        ];

        const DST: [i32; 16] = [
            5,
            i32::MAX.wrapping_add(4),
            i32::MIN.wrapping_add(-4),
            129540,
            -130560,
            32390,
            11835,
            -9877,
            16902884,
            2093,
            -213,
            8498,
            1000064770,
            -1000000096,
            697,
            -8738,
        ];

        let src = _mm512_loadu_si512(SRC.as_ptr().cast::<__m512i>());
        let a = _mm512_loadu_si512(A.as_ptr().cast::<__m512i>());
        let b = _mm512_loadu_si512(B.as_ptr().cast::<__m512i>());
        let dst = _mm512_loadu_si512(DST.as_ptr().cast::<__m512i>());

        assert_eq_m512i(_mm512_dpbusd_epi32(src, a, b), dst);
    }
    test_mm512_dpbusd_epi32();
}

#[target_feature(enable = "avx512bw")]
unsafe fn test_avx512bw() {
    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_packs_epi16() {
        let a = _mm512_set1_epi16(120);

        // Because `packs` instructions do signed saturation, we expect
        // that any value over `i8::MAX` will be saturated to `i8::MAX`, and any value
        // less than `i8::MIN` will also be saturated to `i8::MIN`.
        let b = _mm512_set_epi16(
            200, 200, 200, 200, 200, 200, 200, 200, -200, -200, -200, -200, -200, -200, -200, -200,
            200, 200, 200, 200, 200, 200, 200, 200, -200, -200, -200, -200, -200, -200, -200, -200,
        );

        // The pack* family of instructions in x86 operate in blocks
        // of 128-bit lanes, meaning the first 128-bit lane in `a` is converted and written
        // then the first 128-bit lane of `b`, followed by the second 128-bit lane in `a`, etc...
        // Because we are going from 16-bits to 8-bits our 128-bit block becomes 64-bits in
        // the output register.
        // This leaves us with 8x 8-bit values interleaved in the final register.
        #[rustfmt::skip]
        const DST: [i8; 64] = [
            120, 120, 120, 120, 120, 120, 120, 120,
            i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN,
            120, 120, 120, 120, 120, 120, 120, 120,
            i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX,
            120, 120, 120, 120, 120, 120, 120, 120,
            i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN, i8::MIN,
            120, 120, 120, 120, 120, 120, 120, 120,
            i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX, i8::MAX,
        ];
        let dst = _mm512_loadu_si512(DST.as_ptr().cast::<__m512i>());
        assert_eq_m512i(_mm512_packs_epi16(a, b), dst);
    }
    test_mm512_packs_epi16();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_packus_epi16() {
        let a = _mm512_set1_epi16(120);

        // Because `packus` instructions do unsigned saturation, we expect
        // that any value over `u8::MAX` will be saturated to `u8::MAX`, and any value
        // less than `u8::MIN` will also be saturated to `u8::MIN`.
        let b = _mm512_set_epi16(
            300, 300, 300, 300, 300, 300, 300, 300, -200, -200, -200, -200, -200, -200, -200, -200,
            300, 300, 300, 300, 300, 300, 300, 300, -200, -200, -200, -200, -200, -200, -200, -200,
        );

        // See `test_mm512_packs_epi16` for an explanation of the output structure.
        #[rustfmt::skip]
        const DST: [u8; 64] = [
            120, 120, 120, 120, 120, 120, 120, 120,
            u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN,
            120, 120, 120, 120, 120, 120, 120, 120,
            u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX,
            120, 120, 120, 120, 120, 120, 120, 120,
            u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN, u8::MIN,
            120, 120, 120, 120, 120, 120, 120, 120,
            u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX,
        ];
        let dst = _mm512_loadu_si512(DST.as_ptr().cast::<__m512i>());
        assert_eq_m512i(_mm512_packus_epi16(a, b), dst);
    }
    test_mm512_packus_epi16();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_packs_epi32() {
        let a = _mm512_set1_epi32(8_000);

        // Because `packs` instructions do signed saturation, we expect
        // that any value over `i16::MAX` will be saturated to `i16::MAX`, and any value
        // less than `i16::MIN` will also be saturated to `i16::MIN`.
        let b = _mm512_set_epi32(
            50_000, 50_000, 50_000, 50_000, -50_000, -50_000, -50_000, -50_000, 50_000, 50_000,
            50_000, 50_000, -50_000, -50_000, -50_000, -50_000,
        );

        // See `test_mm512_packs_epi16` for an explanation of the output structure.
        #[rustfmt::skip]
        const DST: [i16; 32] = [
            8_000, 8_000, 8_000, 8_000,
            i16::MIN, i16::MIN, i16::MIN, i16::MIN,
            8_000, 8_000, 8_000, 8_000,
            i16::MAX, i16::MAX, i16::MAX, i16::MAX,
            8_000, 8_000, 8_000, 8_000,
            i16::MIN, i16::MIN, i16::MIN, i16::MIN,
            8_000, 8_000, 8_000, 8_000,
            i16::MAX, i16::MAX, i16::MAX, i16::MAX,
        ];
        let dst = _mm512_loadu_si512(DST.as_ptr().cast::<__m512i>());
        assert_eq_m512i(_mm512_packs_epi32(a, b), dst);
    }
    test_mm512_packs_epi32();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_packus_epi32() {
        let a = _mm512_set1_epi32(8_000);

        // Because `packus` instructions do unsigned saturation, we expect
        // that any value over `u16::MAX` will be saturated to `u16::MAX`, and any value
        // less than `u16::MIN` will also be saturated to `u16::MIN`.
        let b = _mm512_set_epi32(
            80_000, 80_000, 80_000, 80_000, -50_000, -50_000, -50_000, -50_000, 80_000, 80_000,
            80_000, 80_000, -50_000, -50_000, -50_000, -50_000,
        );

        // See `test_mm512_packs_epi16` for an explanation of the output structure.
        #[rustfmt::skip]
        const DST: [u16; 32] = [
            8_000, 8_000, 8_000, 8_000,
            u16::MIN, u16::MIN, u16::MIN, u16::MIN,
            8_000, 8_000, 8_000, 8_000,
            u16::MAX, u16::MAX, u16::MAX, u16::MAX,
            8_000, 8_000, 8_000, 8_000,
            u16::MIN, u16::MIN, u16::MIN, u16::MIN,
            8_000, 8_000, 8_000, 8_000,
            u16::MAX, u16::MAX, u16::MAX, u16::MAX,
        ];
        let dst = _mm512_loadu_si512(DST.as_ptr().cast::<__m512i>());
        assert_eq_m512i(_mm512_packus_epi32(a, b), dst);
    }
    test_mm512_packus_epi32();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_avg_epu8() {
        let a = _mm512_set1_epi8(1);
        let b = _mm512_set1_epi8(1);
        let r = _mm512_avg_epu8(a, b);
        let e = _mm512_set1_epi8(1);
        assert_eq_m512i(r, e);

        // Intermediary sum can overflow, but the final result not.
        let a = _mm512_set1_epi8(u8::MAX as i8);
        let b = _mm512_set1_epi8((u8::MAX - 2) as i8);
        let r = _mm512_avg_epu8(a, b);
        let e = _mm512_set1_epi8((u8::MAX - 1) as i8);
        assert_eq_m512i(r, e);

        // Odd sums are rounded up.
        let a = _mm512_set1_epi8(3);
        let b = _mm512_set1_epi8(6);
        let r = _mm512_avg_epu8(a, b);
        let e = _mm512_set1_epi8(5);
        assert_eq_m512i(r, e);
    }
    test_mm512_avg_epu8();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_avg_epu16() {
        let a = _mm512_set1_epi16(1);
        let b = _mm512_set1_epi16(1);
        let r = _mm512_avg_epu16(a, b);
        let e = _mm512_set1_epi16(1);
        assert_eq_m512i(r, e);

        // Intermediary sum can overflow, but the final result not.
        let a = _mm512_set1_epi16(u16::MAX as i16);
        let b = _mm512_set1_epi16((u16::MAX - 2) as i16);
        let r = _mm512_avg_epu16(a, b);
        let e = _mm512_set1_epi16((u16::MAX - 1) as i16);
        assert_eq_m512i(r, e);

        // Odd sums are rounded up.
        let a = _mm512_set1_epi16(3);
        let b = _mm512_set1_epi16(6);
        let r = _mm512_avg_epu16(a, b);
        let e = _mm512_set1_epi16(5);
        assert_eq_m512i(r, e);
    }
    test_mm512_avg_epu16();

    #[target_feature(enable = "avx512bw")]
    unsafe fn test_mm512_mulhrs_epi16() {
        #[rustfmt::skip]
        let a = _mm512_set_epi16(
            1, 2, 3, 4, 5, 6, 7, 8, i16::MAX, i16::MIN, i16::MIN, -32768, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        #[rustfmt::skip]
        let b = _mm512_set_epi16(
            4, 128, 4, 3, 32767, -1, -32768, 1, i16::MAX, i16::MIN, i16::MAX, -32768, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        #[rustfmt::skip]
        let e = _mm512_set_epi16(
            0, 0, 0, 0, 5, 0, -7, 0, i16::MAX - 1, i16::MIN, -i16::MAX, i16::MIN, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let r = _mm512_mulhrs_epi16(a, b);
        assert_eq_m512i(r, e);
    }
    test_mm512_mulhrs_epi16();
}

#[target_feature(enable = "avx512vbmi,avx512vl")]
unsafe fn test_avx512vbmi() {
    #[target_feature(enable = "avx512vbmi,avx512vl")]
    unsafe fn test_mm256_permutex2var_epi8() {
        let a = transmute([
            0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
        ]);
        let b = transmute([
            32u8, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
            53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        ]);
        let indices = transmute([
            0u8, 15, 16, 31, 32, 47, 48, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224,
            255, 1, 17, 33, 49, 14, 30, 46, 62, 2, 18, 34, 50,
        ]);
        assert_eq!(
            transmute::<_, [u8; 32]>(_mm256_permutex2var_epi8(a, indices, b)),
            [
                0, 15, 16, 31, 32, 47, 48, 63, 0, 31, 32, 63, 0, 31, 32, 63, 0, 31, 32, 63, 1, 17,
                33, 49, 14, 30, 46, 62, 2, 18, 34, 50,
            ],
        );
    }
    test_mm256_permutex2var_epi8();

    #[target_feature(enable = "avx512vbmi")]
    unsafe fn test_mm512_permutex2var_epi8() {
        // For each index byte in `idx`: the low 6 bits (bits [5:0]) select
        // a lane (0..63) within a source vector, the 7th bit (bit [6]) picks
        // the source vector (0 = `a`, 1 = `b`), and the 8th bit (bit [7])
        // is ignored.
        //
        // a[i] = i + 1, b[i] = i + 65.
        #[rustfmt::skip]
        let a = _mm512_set_epi8(
            64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
            48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
            16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,
        );
        #[rustfmt::skip]
        let b = _mm512_set_epi8(
            128u8 as i8, 127, 126, 125, 124, 123, 122, 121,
            120, 119, 118, 117, 116, 115, 114, 113,
            112, 111, 110, 109, 108, 107, 106, 105,
            104, 103, 102, 101, 100,  99,  98,  97,
             96,  95,  94,  93,  92,  91,  90,  89,
             88,  87,  86,  85,  84,  83,  82,  81,
             80,  79,  78,  77,  76,  75,  74,  73,
             72,  71,  70,  69,  68,  67,  66,  65,
        );

        // Indices 0..63: the 7th bit (bit [6]) is clear so all elements
        // come from `a`, and bits [5:0] equal the lane index so each lane
        // reads from the same position.
        #[rustfmt::skip]
        let idx = _mm512_set_epi8(
            63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
            47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32,
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
            15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0,
        );
        assert_eq_m512i(_mm512_permutex2var_epi8(a, idx, b), a);

        // Indices 64..127: the 7th bit (bit [6]) is set so all elements
        // come from `b`, and bits [5:0] still equal the lane index.
        let idx = _mm512_add_epi8(idx, _mm512_set1_epi8(64));
        assert_eq_m512i(_mm512_permutex2var_epi8(a, idx, b), b);

        // Mix: even byte positions from `a`, odd from `b`.
        #[rustfmt::skip]
        let idx = _mm512_set_epi8(
            127u8 as i8, 62, 125, 60, 123, 58, 121, 56,
            119, 54, 117, 52, 115, 50, 113, 48,
            111, 46, 109, 44, 107, 42, 105, 40,
            103, 38, 101, 36,  99, 34,  97, 32,
             95, 30,  93, 28,  91, 26,  89, 24,
             87, 22,  85, 20,  83, 18,  81, 16,
             79, 14,  77, 12,  75, 10,  73,  8,
             71,  6,  69,  4,  67,  2,  65,  0,
        );
        #[rustfmt::skip]
        let e = _mm512_set_epi8(
            128u8 as i8, 63, 126, 61, 124, 59, 122, 57,
            120, 55, 118, 53, 116, 51, 114, 49,
            112, 47, 110, 45, 108, 43, 106, 41,
            104, 39, 102, 37, 100, 35,  98, 33,
             96, 31,  94, 29,  92, 27,  90, 25,
             88, 23,  86, 21,  84, 19,  82, 17,
             80, 15,  78, 13,  76, 11,  74,  9,
             72,  7,  70,  5,  68,  3,  66,  1,
        );
        assert_eq_m512i(_mm512_permutex2var_epi8(a, idx, b), e);

        // Only bits [6:0] of each index are used: bits [5:0] pick the lane,
        // bit 6 selects between `a` and `b`, bit 7 is ignored.
        #[rustfmt::skip]
        let idx = _mm512_set_epi8(
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
              0, -1i8, -128i8, 127, 64, 63, 128u8 as i8, 1,
        );
        // 0       -> 0b_0_000000 -> a[0]  = 1
        // -1      -> 0xFF = 0b_11_111111 -> bit6=1, lane=63 -> b[63] = 128
        // -128    -> 0x80 = 0b_10_000000 -> bit6=0, lane=0  -> a[0]  = 1  (bit7 ignored)
        // 127     -> 0x7F = 0b_01_111111 -> bit6=1, lane=63 -> b[63] = 128
        // 64      -> 0x40 = 0b_01_000000 -> bit6=1, lane=0  -> b[0]  = 65
        // 63      -> 0x3F = 0b_00_111111 -> bit6=0, lane=63 -> a[63] = 64
        // 128u8   -> 0x80 = 0b_10_000000 -> bit6=0, lane=0  -> a[0]  = 1  (bit7 ignored)
        // 1       -> 0b_0_000001 -> a[1]  = 2
        #[rustfmt::skip]
        let e = _mm512_set_epi8(
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
            1, 128u8 as i8, 1, 128u8 as i8, 65, 64, 1, 2,
        );
        assert_eq_m512i(_mm512_permutex2var_epi8(a, idx, b), e);
    }
    test_mm512_permutex2var_epi8();

    #[target_feature(enable = "avx512vbmi")]
    unsafe fn test_mm512_permutexvar_epi8() {
        // Only the lower 6 bits of the index are used, the rest is masked off.
        #[rustfmt::skip]
        let idx_arr: [u8; 64] = [
            34, 58, 27, 72, 19, 38, 53,  0, 44, 15, 29, 81, 20, 35, 62,  6,
            24, 49, 10, 68, 22, 57, 40, 13, 52,  1, 30, 95, 16, 33,  4, 55,
            26, 47, 11, 74, 21, 59, 36,  8, 50,  3, 28, 99, 14, 45, 61,  2,
            18, 39,  7, 64, 23, 54,  9,127, 12, 31, 88,  5, 42, 17,  0, u8::MAX,
        ];

        #[rustfmt::skip]
        let a_arr: [i8; 64] = [
             -93,  -94,  -95,  -96,  -97,  -98,  -99, -100,
            -101, -102, -103, -104, -105, -106, -107, -108,
            -109, -110, -111, -112, -113, -114, -115, -116,
            -117, -118, -119, -120, -121, -122, -123, -124,
            -125, -126, -127, -128,  127,  126,  125,  124,
             123,  122,  121,  120,  119,  118,  117,  116,
             115,  114,  113,  112,  111,  110,  109,  108,
             107,  106,  105,  104,  103,  102,  101,  100,
        ];

        let idx = transmute(idx_arr);
        let a = transmute(a_arr);

        let r = _mm512_permutexvar_epi8(idx, a);

        let e_arr = std::array::from_fn(|i| a_arr[(idx_arr[i] & 0b0011_1111) as usize]);
        let e = transmute::<[i8; 64], _>(e_arr);

        assert_eq_m512i(r, e);
    }
    test_mm512_permutexvar_epi8();

    #[target_feature(enable = "avx512vbmi,avx512vl")]
    unsafe fn test_mm256_permutexvar_epi8() {
        // Only the lower 5 bits of the index are used, the rest is masked off.
        #[rustfmt::skip]
        let idx_arr: [u8; 32] = [
            26, 47, 11, 42, 21, 59, 36,  8,
            18,  3, 28, 31, 14, 45, 29,  2,
            24, 17, 10, 30, 22, 25, 12, 13,
            20,  1,  6, 15, 16,  9,  0, u8::MAX,
        ];

        #[rustfmt::skip]
        let a_arr: [i8; 32] = [
            -93, -94, -95, -96, -97, -98, -99, -100,
            -101, -102, -103, -104, -105, -106, -107, -108,
            -109, -110, -111, -112, -113, -114, -115, -116,
            -117, -118, -119, -120, -121, -122, -123, -124,
        ];

        let idx = transmute(idx_arr);
        let a = transmute(a_arr);
        let r = _mm256_permutexvar_epi8(idx, a);

        let e_arr = std::array::from_fn(|i| a_arr[(idx_arr[i] & 0b0001_1111) as usize]);
        let e = transmute::<[i8; 32], _>(e_arr);

        assert_eq_m256i(r, e);
    }
    test_mm256_permutexvar_epi8();

    #[target_feature(enable = "avx512vbmi,avx512vl")]
    unsafe fn test_mm_permutexvar_epi8() {
        // Only the lower 4 bits of the index are used, the rest is masked off.
        #[rustfmt::skip]
        let idx_arr: [u8; 16] = [
            14, 3, 12, 7,
            8, 1, 10, 15,
            4, 9, 2, 13,
            6, 11, 0, u8::MAX,
        ];

        #[rustfmt::skip]
        let a_arr: [i8; 16] = [
            -93, -94, -95, -96,
            -97, -98, -99, -100,
            -101, -102, -103, -104,
            -105, -106, -107, -108,
        ];

        let idx = transmute(idx_arr);
        let a = transmute(a_arr);
        let r = _mm_permutexvar_epi8(idx, a);

        let e_arr = std::array::from_fn(|i| a_arr[(idx_arr[i] & 0b0000_1111) as usize]);
        let e = transmute::<[i8; 16], _>(e_arr);

        assert_eq_m128i(r, e);
    }
    test_mm_permutexvar_epi8();
}

#[track_caller]
unsafe fn assert_eq_m512i(a: __m512i, b: __m512i) {
    assert_eq!(transmute::<_, [u16; 32]>(a), transmute::<_, [u16; 32]>(b))
}

#[track_caller]
unsafe fn assert_eq_m256i(a: __m256i, b: __m256i) {
    assert_eq!(transmute::<_, [u64; 4]>(a), transmute::<_, [u64; 4]>(b))
}

#[track_caller]
unsafe fn assert_eq_m128i(a: __m128i, b: __m128i) {
    assert_eq!(transmute::<_, [u64; 2]>(a), transmute::<_, [u64; 2]>(b))
}
