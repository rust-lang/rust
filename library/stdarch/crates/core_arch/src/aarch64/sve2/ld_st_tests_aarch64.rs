// This code is automatically generated. DO NOT MODIFY.
//
// Instead, modify `crates/stdarch-gen-arm/spec/sve` and run the following command to re-generate
// this file:
//
// ```
// cargo run --bin=stdarch-gen-arm -- crates/stdarch-gen-arm/spec
// ```
#![allow(unused)]
use super::*;
#[cfg(target_has_reliable_f16b)]
use core::num::f16b as bfloat16_t;
use std::boxed::Box;
use std::convert::{TryFrom, TryInto};
use std::sync::LazyLock;
use std::vec::Vec;
use stdarch_test::simd_test;
#[cfg(target_has_reliable_f16b)]
static BFLOAT16_T_DATA: LazyLock<[bfloat16_t; 128 * 5]> = LazyLock::new(|| {
    (0..128 * 5)
        .map(|i| bfloat16_t::from_bits(i as u16))
        .collect::<Vec<_>>()
        .try_into()
        .expect("BF16 data incorrectly initialised")
});
#[cfg(target_has_reliable_f16b)]
#[target_feature(enable = "sve,bf16")]
fn assert_vector_matches_bfloat16_t(
    vector: svbfloat16_t,
    expected: svbfloat16_t,
    defined: svbool_t,
) {
    assert_vector_matches_u16(
        svreinterpret_u16_bf16(vector),
        svreinterpret_u16_bf16(expected),
        defined,
    )
}
static F32_DATA: LazyLock<[f32; 64 * 5]> = LazyLock::new(|| {
    (0..64 * 5)
        .map(|i| i as f32)
        .collect::<Vec<_>>()
        .try_into()
        .expect("f32 data incorrectly initialised")
});
static F64_DATA: LazyLock<[f64; 32 * 5]> = LazyLock::new(|| {
    (0..32 * 5)
        .map(|i| i as f64)
        .collect::<Vec<_>>()
        .try_into()
        .expect("f64 data incorrectly initialised")
});
static I8_DATA: LazyLock<[i8; 256 * 5]> = LazyLock::new(|| {
    (0..256 * 5)
        .map(|i| ((i + 128) % 256 - 128) as i8)
        .collect::<Vec<_>>()
        .try_into()
        .expect("i8 data incorrectly initialised")
});
static I16_DATA: LazyLock<[i16; 128 * 5]> = LazyLock::new(|| {
    (0..128 * 5)
        .map(|i| i as i16)
        .collect::<Vec<_>>()
        .try_into()
        .expect("i16 data incorrectly initialised")
});
static I32_DATA: LazyLock<[i32; 64 * 5]> = LazyLock::new(|| {
    (0..64 * 5)
        .map(|i| i as i32)
        .collect::<Vec<_>>()
        .try_into()
        .expect("i32 data incorrectly initialised")
});
static I64_DATA: LazyLock<[i64; 32 * 5]> = LazyLock::new(|| {
    (0..32 * 5)
        .map(|i| i as i64)
        .collect::<Vec<_>>()
        .try_into()
        .expect("i64 data incorrectly initialised")
});
static U8_DATA: LazyLock<[u8; 256 * 5]> = LazyLock::new(|| {
    (0..256 * 5)
        .map(|i| i as u8)
        .collect::<Vec<_>>()
        .try_into()
        .expect("u8 data incorrectly initialised")
});
static U16_DATA: LazyLock<[u16; 128 * 5]> = LazyLock::new(|| {
    (0..128 * 5)
        .map(|i| i as u16)
        .collect::<Vec<_>>()
        .try_into()
        .expect("u16 data incorrectly initialised")
});
static U32_DATA: LazyLock<[u32; 64 * 5]> = LazyLock::new(|| {
    (0..64 * 5)
        .map(|i| i as u32)
        .collect::<Vec<_>>()
        .try_into()
        .expect("u32 data incorrectly initialised")
});
static U64_DATA: LazyLock<[u64; 32 * 5]> = LazyLock::new(|| {
    (0..32 * 5)
        .map(|i| i as u64)
        .collect::<Vec<_>>()
        .try_into()
        .expect("u64 data incorrectly initialised")
});
#[target_feature(enable = "sve")]
fn assert_vector_matches_f32(vector: svfloat32_t, expected: svfloat32_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b32(), defined));
    let cmp = svcmpne_f32(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_f64(vector: svfloat64_t, expected: svfloat64_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b64(), defined));
    let cmp = svcmpne_f64(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_i8(vector: svint8_t, expected: svint8_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b8(), defined));
    let cmp = svcmpne_s8(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_i16(vector: svint16_t, expected: svint16_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b16(), defined));
    let cmp = svcmpne_s16(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_i32(vector: svint32_t, expected: svint32_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b32(), defined));
    let cmp = svcmpne_s32(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_i64(vector: svint64_t, expected: svint64_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b64(), defined));
    let cmp = svcmpne_s64(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_u8(vector: svuint8_t, expected: svuint8_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b8(), defined));
    let cmp = svcmpne_u8(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_u16(vector: svuint16_t, expected: svuint16_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b16(), defined));
    let cmp = svcmpne_u16(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_u32(vector: svuint32_t, expected: svuint32_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b32(), defined));
    let cmp = svcmpne_u32(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[target_feature(enable = "sve")]
fn assert_vector_matches_u64(vector: svuint64_t, expected: svuint64_t, defined: svbool_t) {
    assert!(svptest_first(svptrue_b64(), defined));
    let cmp = svcmpne_u64(defined, vector, expected);
    assert!(!svptest_any(defined, cmp))
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_s64index_f64_with_svstnt1_scatter_s64index_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let indices = svindex_s64(0, 1);
    svstnt1_scatter_s64index_f64(svptrue_b64(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_s64index_f64(svptrue_b64(), storage.as_ptr() as *const f64, indices);
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_s64index_s64_with_svstnt1_scatter_s64index_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1_scatter_s64index_s64(svptrue_b64(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_s64index_s64(svptrue_b64(), storage.as_ptr() as *const i64, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_s64index_u64_with_svstnt1_scatter_s64index_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1_scatter_s64index_u64(svptrue_b64(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_s64index_u64(svptrue_b64(), storage.as_ptr() as *const u64, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64index_f64_with_svstnt1_scatter_u64index_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let indices = svindex_u64(0, 1);
    svstnt1_scatter_u64index_f64(svptrue_b64(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u64index_f64(svptrue_b64(), storage.as_ptr() as *const f64, indices);
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64index_s64_with_svstnt1_scatter_u64index_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1_scatter_u64index_s64(svptrue_b64(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u64index_s64(svptrue_b64(), storage.as_ptr() as *const i64, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64index_u64_with_svstnt1_scatter_u64index_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1_scatter_u64index_u64(svptrue_b64(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u64index_u64(svptrue_b64(), storage.as_ptr() as *const u64, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_s64offset_f64_with_svstnt1_scatter_s64offset_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let offsets = svindex_s64(0, 8u32.try_into().unwrap());
    svstnt1_scatter_s64offset_f64(svptrue_b64(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_s64offset_f64(svptrue_b64(), storage.as_ptr() as *const f64, offsets);
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_s64offset_s64_with_svstnt1_scatter_s64offset_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 8u32.try_into().unwrap());
    svstnt1_scatter_s64offset_s64(svptrue_b64(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_s64offset_s64(svptrue_b64(), storage.as_ptr() as *const i64, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_s64offset_u64_with_svstnt1_scatter_s64offset_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 8u32.try_into().unwrap());
    svstnt1_scatter_s64offset_u64(svptrue_b64(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_s64offset_u64(svptrue_b64(), storage.as_ptr() as *const u64, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32offset_f32_with_svstnt1_scatter_u32offset_f32() {
    let mut storage = [0 as f32; 320usize];
    let data = svcvt_f32_s32_x(
        svptrue_b32(),
        svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let offsets = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32offset_f32(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f32 || val == i as f32);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u32offset_f32(svptrue_b32(), storage.as_ptr() as *const f32, offsets);
    let defined = svrdffr();
    assert_vector_matches_f32(
        loaded,
        svcvt_f32_s32_x(
            svptrue_b32(),
            svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32offset_s32_with_svstnt1_scatter_u32offset_s32() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32offset_s32(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u32offset_s32(svptrue_b32(), storage.as_ptr() as *const i32, offsets);
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32offset_u32_with_svstnt1_scatter_u32offset_u32() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32offset_u32(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u32offset_u32(svptrue_b32(), storage.as_ptr() as *const u32, offsets);
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64offset_f64_with_svstnt1_scatter_u64offset_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    svstnt1_scatter_u64offset_f64(svptrue_b64(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u64offset_f64(svptrue_b64(), storage.as_ptr() as *const f64, offsets);
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64offset_s64_with_svstnt1_scatter_u64offset_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    svstnt1_scatter_u64offset_s64(svptrue_b64(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u64offset_s64(svptrue_b64(), storage.as_ptr() as *const i64, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64offset_u64_with_svstnt1_scatter_u64offset_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    svstnt1_scatter_u64offset_u64(svptrue_b64(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded =
        svldnt1_gather_u64offset_u64(svptrue_b64(), storage.as_ptr() as *const u64, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_f64_with_svstnt1_scatter_u64base_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_f64(svptrue_b64(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_f64(svptrue_b64(), bases);
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_s64_with_svstnt1_scatter_u64base_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_s64(svptrue_b64(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_s64(svptrue_b64(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_u64_with_svstnt1_scatter_u64base_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_u64(svptrue_b64(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_u64(svptrue_b64(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32base_index_f32_with_svstnt1_scatter_u32base_index_f32() {
    let mut storage = [0 as f32; 320usize];
    let data = svcvt_f32_s32_x(
        svptrue_b32(),
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let bases = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32base_index_f32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 / (4u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f32 || val == i as f32);
    }
    svsetffr();
    let loaded = svldnt1_gather_u32base_index_f32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 / (4u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_f32(
        loaded,
        svcvt_f32_s32_x(
            svptrue_b32(),
            svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32base_index_s32_with_svstnt1_scatter_u32base_index_s32() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32base_index_s32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 / (4u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1_gather_u32base_index_s32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 / (4u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32base_index_u32_with_svstnt1_scatter_u32base_index_u32() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32base_index_u32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 / (4u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded = svldnt1_gather_u32base_index_u32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 / (4u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_index_f64_with_svstnt1_scatter_u64base_index_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_index_f64(svptrue_b64(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_index_f64(svptrue_b64(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_index_s64_with_svstnt1_scatter_u64base_index_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_index_s64(svptrue_b64(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_index_s64(svptrue_b64(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_index_u64_with_svstnt1_scatter_u64base_index_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_index_u64(svptrue_b64(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_index_u64(svptrue_b64(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32base_offset_f32_with_svstnt1_scatter_u32base_offset_f32() {
    let mut storage = [0 as f32; 320usize];
    let data = svcvt_f32_s32_x(
        svptrue_b32(),
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let bases = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32base_offset_f32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 + 4u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f32 || val == i as f32);
    }
    svsetffr();
    let loaded = svldnt1_gather_u32base_offset_f32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 + 4u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_f32(
        loaded,
        svcvt_f32_s32_x(
            svptrue_b32(),
            svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32base_offset_s32_with_svstnt1_scatter_u32base_offset_s32() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32base_offset_s32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 + 4u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1_gather_u32base_offset_s32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 + 4u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u32base_offset_u32_with_svstnt1_scatter_u32base_offset_u32() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 4u32.try_into().unwrap());
    svstnt1_scatter_u32base_offset_u32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 + 4u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded = svldnt1_gather_u32base_offset_u32(
        svptrue_b32(),
        bases,
        storage.as_ptr() as i64 + 4u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_offset_f64_with_svstnt1_scatter_u64base_offset_f64() {
    let mut storage = [0 as f64; 160usize];
    let data = svcvt_f64_s64_x(
        svptrue_b64(),
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
    );
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_offset_f64(svptrue_b64(), bases, 8u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as f64 || val == i as f64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_offset_f64(svptrue_b64(), bases, 8u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_f64(
        loaded,
        svcvt_f64_s64_x(
            svptrue_b64(),
            svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        ),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_offset_s64_with_svstnt1_scatter_u64base_offset_s64() {
    let mut storage = [0 as i64; 160usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_offset_s64(svptrue_b64(), bases, 8u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i64 || val == i as i64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_offset_s64(svptrue_b64(), bases, 8u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1_gather_u64base_offset_u64_with_svstnt1_scatter_u64base_offset_u64() {
    let mut storage = [0 as u64; 160usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 8u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b64(), bases, offsets);
    svstnt1_scatter_u64base_offset_u64(svptrue_b64(), bases, 8u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u64 || val == i as u64);
    }
    svsetffr();
    let loaded = svldnt1_gather_u64base_offset_u64(svptrue_b64(), bases, 8u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_s64offset_s64_with_svstnt1b_scatter_s64offset_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_s64offset_s64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded =
        svldnt1sb_gather_s64offset_s64(svptrue_b8(), storage.as_ptr() as *const i8, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_s64offset_s64_with_svstnt1h_scatter_s64offset_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_s64offset_s64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_s64offset_s64(svptrue_b16(), storage.as_ptr() as *const i16, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_s64offset_s64_with_svstnt1w_scatter_s64offset_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_s64offset_s64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_s64offset_s64(svptrue_b32(), storage.as_ptr() as *const i32, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_s64offset_u64_with_svstnt1b_scatter_s64offset_u64() {
    let mut storage = [0 as u8; 1280usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_s64offset_u64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u8 || val == i as u8);
    }
    svsetffr();
    let loaded =
        svldnt1sb_gather_s64offset_u64(svptrue_b8(), storage.as_ptr() as *const i8, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_s64offset_u64_with_svstnt1h_scatter_s64offset_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_s64offset_u64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_s64offset_u64(svptrue_b16(), storage.as_ptr() as *const i16, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_s64offset_u64_with_svstnt1w_scatter_s64offset_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_s64offset_u64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_s64offset_u64(svptrue_b32(), storage.as_ptr() as *const i32, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u32offset_s32_with_svstnt1b_scatter_u32offset_s32() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32offset_s32(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded =
        svldnt1sb_gather_u32offset_s32(svptrue_b8(), storage.as_ptr() as *const i8, offsets);
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u32offset_s32_with_svstnt1h_scatter_u32offset_s32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32offset_s32(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u32offset_s32(svptrue_b16(), storage.as_ptr() as *const i16, offsets);
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u32offset_u32_with_svstnt1b_scatter_u32offset_u32() {
    let mut storage = [0 as u8; 1280usize];
    let data = svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32offset_u32(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u8 || val == i as u8);
    }
    svsetffr();
    let loaded =
        svldnt1sb_gather_u32offset_u32(svptrue_b8(), storage.as_ptr() as *const i8, offsets);
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u32offset_u32_with_svstnt1h_scatter_u32offset_u32() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32offset_u32(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u32offset_u32(svptrue_b16(), storage.as_ptr() as *const i16, offsets);
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u64offset_s64_with_svstnt1b_scatter_u64offset_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u64offset_s64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded =
        svldnt1sb_gather_u64offset_s64(svptrue_b8(), storage.as_ptr() as *const i8, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64offset_s64_with_svstnt1h_scatter_u64offset_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u64offset_s64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u64offset_s64(svptrue_b16(), storage.as_ptr() as *const i16, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64offset_s64_with_svstnt1w_scatter_u64offset_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_u64offset_s64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_u64offset_s64(svptrue_b32(), storage.as_ptr() as *const i32, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u64offset_u64_with_svstnt1b_scatter_u64offset_u64() {
    let mut storage = [0 as u8; 1280usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u64offset_u64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u8 || val == i as u8);
    }
    svsetffr();
    let loaded =
        svldnt1sb_gather_u64offset_u64(svptrue_b8(), storage.as_ptr() as *const i8, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64offset_u64_with_svstnt1h_scatter_u64offset_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u64offset_u64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u64offset_u64(svptrue_b16(), storage.as_ptr() as *const i16, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64offset_u64_with_svstnt1w_scatter_u64offset_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_u64offset_u64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_u64offset_u64(svptrue_b32(), storage.as_ptr() as *const i32, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u32base_offset_s32_with_svstnt1b_scatter_u32base_offset_s32() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32base_offset_s32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1sb_gather_u32base_offset_s32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u32base_offset_s32_with_svstnt1h_scatter_u32base_offset_s32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_offset_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u32base_offset_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u32base_offset_u32_with_svstnt1b_scatter_u32base_offset_u32() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32base_offset_u32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1sb_gather_u32base_offset_u32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u32base_offset_u32_with_svstnt1h_scatter_u32base_offset_u32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_offset_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u32base_offset_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u64base_offset_s64_with_svstnt1b_scatter_u64base_offset_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_offset_s64(svptrue_b8(), bases, 1u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1sb_gather_u64base_offset_s64(svptrue_b8(), bases, 1u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64base_offset_s64_with_svstnt1h_scatter_u64base_offset_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_offset_s64(svptrue_b16(), bases, 2u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u64base_offset_s64(svptrue_b16(), bases, 2u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64base_offset_s64_with_svstnt1w_scatter_u64base_offset_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_offset_s64(svptrue_b32(), bases, 4u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_u64base_offset_s64(svptrue_b32(), bases, 4u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u64base_offset_u64_with_svstnt1b_scatter_u64base_offset_u64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_offset_u64(svptrue_b8(), bases, 1u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1sb_gather_u64base_offset_u64(svptrue_b8(), bases, 1u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64base_offset_u64_with_svstnt1h_scatter_u64base_offset_u64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_offset_u64(svptrue_b16(), bases, 2u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u64base_offset_u64(svptrue_b16(), bases, 2u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64base_offset_u64_with_svstnt1w_scatter_u64base_offset_u64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_offset_u64(svptrue_b32(), bases, 4u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_u64base_offset_u64(svptrue_b32(), bases, 4u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u64base_s64_with_svstnt1b_scatter_u64base_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_s64(svptrue_b8(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1sb_gather_u64base_s64(svptrue_b8(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64base_s64_with_svstnt1h_scatter_u64base_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_s64(svptrue_b16(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u64base_s64(svptrue_b16(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64base_s64_with_svstnt1w_scatter_u64base_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_s64(svptrue_b32(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1sw_gather_u64base_s64(svptrue_b32(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sb_gather_u64base_u64_with_svstnt1b_scatter_u64base_u64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_u64(svptrue_b8(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1sb_gather_u64base_u64(svptrue_b8(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64base_u64_with_svstnt1h_scatter_u64base_u64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_u64(svptrue_b16(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u64base_u64(svptrue_b16(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64base_u64_with_svstnt1w_scatter_u64base_u64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_u64(svptrue_b32(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1sw_gather_u64base_u64(svptrue_b32(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_s64index_s64_with_svstnt1h_scatter_s64index_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1h_scatter_s64index_s64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_s64index_s64(svptrue_b16(), storage.as_ptr() as *const i16, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_s64index_s64_with_svstnt1w_scatter_s64index_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1w_scatter_s64index_s64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_s64index_s64(svptrue_b32(), storage.as_ptr() as *const i32, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_s64index_u64_with_svstnt1h_scatter_s64index_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1h_scatter_s64index_u64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_s64index_u64(svptrue_b16(), storage.as_ptr() as *const i16, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_s64index_u64_with_svstnt1w_scatter_s64index_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1w_scatter_s64index_u64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_s64index_u64(svptrue_b32(), storage.as_ptr() as *const i32, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64index_s64_with_svstnt1h_scatter_u64index_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1h_scatter_u64index_s64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u64index_s64(svptrue_b16(), storage.as_ptr() as *const i16, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64index_s64_with_svstnt1w_scatter_u64index_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1w_scatter_u64index_s64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_u64index_s64(svptrue_b32(), storage.as_ptr() as *const i32, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64index_u64_with_svstnt1h_scatter_u64index_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1h_scatter_u64index_u64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1sh_gather_u64index_u64(svptrue_b16(), storage.as_ptr() as *const i16, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64index_u64_with_svstnt1w_scatter_u64index_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1w_scatter_u64index_u64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1sw_gather_u64index_u64(svptrue_b32(), storage.as_ptr() as *const i32, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u32base_index_s32_with_svstnt1h_scatter_u32base_index_s32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_index_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u32base_index_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u32base_index_u32_with_svstnt1h_scatter_u32base_index_u32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_index_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u32base_index_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64base_index_s64_with_svstnt1h_scatter_u64base_index_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_index_s64(svptrue_b16(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u64base_index_s64(svptrue_b16(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64base_index_s64_with_svstnt1w_scatter_u64base_index_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_index_s64(svptrue_b32(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1sw_gather_u64base_index_s64(svptrue_b32(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sh_gather_u64base_index_u64_with_svstnt1h_scatter_u64base_index_u64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_index_u64(svptrue_b16(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1sh_gather_u64base_index_u64(svptrue_b16(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1sw_gather_u64base_index_u64_with_svstnt1w_scatter_u64base_index_u64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_index_u64(svptrue_b32(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1sw_gather_u64base_index_u64(svptrue_b32(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_s64offset_s64_with_svstnt1b_scatter_s64offset_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_s64offset_s64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded =
        svldnt1ub_gather_s64offset_s64(svptrue_b8(), storage.as_ptr() as *const u8, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_s64offset_s64_with_svstnt1h_scatter_s64offset_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_s64offset_s64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_s64offset_s64(svptrue_b16(), storage.as_ptr() as *const u16, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_s64offset_s64_with_svstnt1w_scatter_s64offset_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_s64offset_s64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_s64offset_s64(svptrue_b32(), storage.as_ptr() as *const u32, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_s64offset_u64_with_svstnt1b_scatter_s64offset_u64() {
    let mut storage = [0 as u8; 1280usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_s64offset_u64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u8 || val == i as u8);
    }
    svsetffr();
    let loaded =
        svldnt1ub_gather_s64offset_u64(svptrue_b8(), storage.as_ptr() as *const u8, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_s64offset_u64_with_svstnt1h_scatter_s64offset_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_s64offset_u64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_s64offset_u64(svptrue_b16(), storage.as_ptr() as *const u16, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_s64offset_u64_with_svstnt1w_scatter_s64offset_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_s64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_s64offset_u64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_s64offset_u64(svptrue_b32(), storage.as_ptr() as *const u32, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u32offset_s32_with_svstnt1b_scatter_u32offset_s32() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32offset_s32(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded =
        svldnt1ub_gather_u32offset_s32(svptrue_b8(), storage.as_ptr() as *const u8, offsets);
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u32offset_s32_with_svstnt1h_scatter_u32offset_s32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32offset_s32(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u32offset_s32(svptrue_b16(), storage.as_ptr() as *const u16, offsets);
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u32offset_u32_with_svstnt1b_scatter_u32offset_u32() {
    let mut storage = [0 as u8; 1280usize];
    let data = svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32offset_u32(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u8 || val == i as u8);
    }
    svsetffr();
    let loaded =
        svldnt1ub_gather_u32offset_u32(svptrue_b8(), storage.as_ptr() as *const u8, offsets);
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u32offset_u32_with_svstnt1h_scatter_u32offset_u32() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32offset_u32(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u32offset_u32(svptrue_b16(), storage.as_ptr() as *const u16, offsets);
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u64offset_s64_with_svstnt1b_scatter_u64offset_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u64offset_s64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded =
        svldnt1ub_gather_u64offset_s64(svptrue_b8(), storage.as_ptr() as *const u8, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64offset_s64_with_svstnt1h_scatter_u64offset_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u64offset_s64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u64offset_s64(svptrue_b16(), storage.as_ptr() as *const u16, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64offset_s64_with_svstnt1w_scatter_u64offset_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_u64offset_s64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_u64offset_s64(svptrue_b32(), storage.as_ptr() as *const u32, offsets);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u64offset_u64_with_svstnt1b_scatter_u64offset_u64() {
    let mut storage = [0 as u8; 1280usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u64offset_u64(svptrue_b8(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u8 || val == i as u8);
    }
    svsetffr();
    let loaded =
        svldnt1ub_gather_u64offset_u64(svptrue_b8(), storage.as_ptr() as *const u8, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64offset_u64_with_svstnt1h_scatter_u64offset_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u64offset_u64(svptrue_b16(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u64offset_u64(svptrue_b16(), storage.as_ptr() as *const u16, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64offset_u64_with_svstnt1w_scatter_u64offset_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    svstnt1w_scatter_u64offset_u64(svptrue_b32(), storage.as_mut_ptr(), offsets, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_u64offset_u64(svptrue_b32(), storage.as_ptr() as *const u32, offsets);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u32base_offset_s32_with_svstnt1b_scatter_u32base_offset_s32() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32base_offset_s32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1ub_gather_u32base_offset_s32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u32base_offset_s32_with_svstnt1h_scatter_u32base_offset_s32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_offset_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u32base_offset_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u32base_offset_u32_with_svstnt1b_scatter_u32base_offset_u32() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 1u32.try_into().unwrap());
    svstnt1b_scatter_u32base_offset_u32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1ub_gather_u32base_offset_u32(
        svptrue_b8(),
        bases,
        storage.as_ptr() as i64 + 1u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u32base_offset_u32_with_svstnt1h_scatter_u32base_offset_u32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_offset_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u32base_offset_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 + 2u32 as i64,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u64base_offset_s64_with_svstnt1b_scatter_u64base_offset_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_offset_s64(svptrue_b8(), bases, 1u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1ub_gather_u64base_offset_s64(svptrue_b8(), bases, 1u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64base_offset_s64_with_svstnt1h_scatter_u64base_offset_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_offset_s64(svptrue_b16(), bases, 2u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u64base_offset_s64(svptrue_b16(), bases, 2u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64base_offset_s64_with_svstnt1w_scatter_u64base_offset_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_offset_s64(svptrue_b32(), bases, 4u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_u64base_offset_s64(svptrue_b32(), bases, 4u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u64base_offset_u64_with_svstnt1b_scatter_u64base_offset_u64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_offset_u64(svptrue_b8(), bases, 1u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1ub_gather_u64base_offset_u64(svptrue_b8(), bases, 1u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64base_offset_u64_with_svstnt1h_scatter_u64base_offset_u64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_offset_u64(svptrue_b16(), bases, 2u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u64base_offset_u64(svptrue_b16(), bases, 2u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64base_offset_u64_with_svstnt1w_scatter_u64base_offset_u64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_offset_u64(svptrue_b32(), bases, 4u32.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_u64base_offset_u64(svptrue_b32(), bases, 4u32.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u64base_s64_with_svstnt1b_scatter_u64base_s64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_s64(svptrue_b8(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1ub_gather_u64base_s64(svptrue_b8(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64base_s64_with_svstnt1h_scatter_u64base_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_s64(svptrue_b16(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u64base_s64(svptrue_b16(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64base_s64_with_svstnt1w_scatter_u64base_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_s64(svptrue_b32(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1uw_gather_u64base_s64(svptrue_b32(), bases);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1ub_gather_u64base_u64_with_svstnt1b_scatter_u64base_u64() {
    let mut storage = [0 as i8; 1280usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 1u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b8(), bases, offsets);
    svstnt1b_scatter_u64base_u64(svptrue_b8(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i8 || val == i as i8);
    }
    svsetffr();
    let loaded = svldnt1ub_gather_u64base_u64(svptrue_b8(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64base_u64_with_svstnt1h_scatter_u64base_u64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_u64(svptrue_b16(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u64base_u64(svptrue_b16(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64base_u64_with_svstnt1w_scatter_u64base_u64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_u64(svptrue_b32(), bases, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1uw_gather_u64base_u64(svptrue_b32(), bases);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_s64index_s64_with_svstnt1h_scatter_s64index_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1h_scatter_s64index_s64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_s64index_s64(svptrue_b16(), storage.as_ptr() as *const u16, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_s64index_s64_with_svstnt1w_scatter_s64index_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1w_scatter_s64index_s64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_s64index_s64(svptrue_b32(), storage.as_ptr() as *const u32, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_s64index_u64_with_svstnt1h_scatter_s64index_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1h_scatter_s64index_u64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_s64index_u64(svptrue_b16(), storage.as_ptr() as *const u16, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_s64index_u64_with_svstnt1w_scatter_s64index_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_s64(0, 1);
    svstnt1w_scatter_s64index_u64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_s64index_u64(svptrue_b32(), storage.as_ptr() as *const u32, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64index_s64_with_svstnt1h_scatter_u64index_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1h_scatter_u64index_s64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u64index_s64(svptrue_b16(), storage.as_ptr() as *const u16, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64index_s64_with_svstnt1w_scatter_u64index_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1w_scatter_u64index_s64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_u64index_s64(svptrue_b32(), storage.as_ptr() as *const u32, indices);
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64index_u64_with_svstnt1h_scatter_u64index_u64() {
    let mut storage = [0 as u16; 640usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1h_scatter_u64index_u64(svptrue_b16(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u16 || val == i as u16);
    }
    svsetffr();
    let loaded =
        svldnt1uh_gather_u64index_u64(svptrue_b16(), storage.as_ptr() as *const u16, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64index_u64_with_svstnt1w_scatter_u64index_u64() {
    let mut storage = [0 as u32; 320usize];
    let data = svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let indices = svindex_u64(0, 1);
    svstnt1w_scatter_u64index_u64(svptrue_b32(), storage.as_mut_ptr(), indices, data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as u32 || val == i as u32);
    }
    svsetffr();
    let loaded =
        svldnt1uw_gather_u64index_u64(svptrue_b32(), storage.as_ptr() as *const u32, indices);
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((0usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u32base_index_s32_with_svstnt1h_scatter_u32base_index_s32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_index_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u32base_index_s32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_i32(
        loaded,
        svindex_s32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u32base_index_u32_with_svstnt1h_scatter_u32base_index_u32() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svindex_u32(0, 2u32.try_into().unwrap());
    svstnt1h_scatter_u32base_index_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
        data,
    );
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u32base_index_u32(
        svptrue_b16(),
        bases,
        storage.as_ptr() as i64 / (2u32 as i64) + 1,
    );
    let defined = svrdffr();
    assert_vector_matches_u32(
        loaded,
        svindex_u32((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64base_index_s64_with_svstnt1h_scatter_u64base_index_s64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_index_s64(svptrue_b16(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u64base_index_s64(svptrue_b16(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64base_index_s64_with_svstnt1w_scatter_u64base_index_s64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_index_s64(svptrue_b32(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1uw_gather_u64base_index_s64(svptrue_b32(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_i64(
        loaded,
        svindex_s64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uh_gather_u64base_index_u64_with_svstnt1h_scatter_u64base_index_u64() {
    let mut storage = [0 as i16; 640usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 2u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b16(), bases, offsets);
    svstnt1h_scatter_u64base_index_u64(svptrue_b16(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i16 || val == i as i16);
    }
    svsetffr();
    let loaded = svldnt1uh_gather_u64base_index_u64(svptrue_b16(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[simd_test(enable = "sve,sve2")]
unsafe fn test_svldnt1uw_gather_u64base_index_u64_with_svstnt1w_scatter_u64base_index_u64() {
    let mut storage = [0 as i32; 320usize];
    let data = svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap());
    let bases = svdup_n_u64(storage.as_ptr() as u64);
    let offsets = svindex_u64(0, 4u32.try_into().unwrap());
    let bases = svadd_u64_x(svptrue_b32(), bases, offsets);
    svstnt1w_scatter_u64base_index_u64(svptrue_b32(), bases, 1.try_into().unwrap(), data);
    for (i, &val) in storage.iter().enumerate() {
        assert!(val == 0 as i32 || val == i as i32);
    }
    svsetffr();
    let loaded = svldnt1uw_gather_u64base_index_u64(svptrue_b32(), bases, 1.try_into().unwrap());
    let defined = svrdffr();
    assert_vector_matches_u64(
        loaded,
        svindex_u64((1usize).try_into().unwrap(), 1usize.try_into().unwrap()),
        defined,
    );
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld1q_gather_u64base_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = 0isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(1usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut addresses = [0u64; 32usize];
            for block in 0..blocks {
                addresses[2 * block] =
                    storage.as_ptr().add(guard + (blocks - 1 - block) * 16) as u64;
                addresses[2 * block + 1] = storage.as_ptr().add(guard) as u64;
            }
            let addresses = svld1_u64(svptrue_b64(), addresses.as_ptr());
            let loaded = svld1q_gather_u64base_bf16(pg, addresses);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(svptrue_b16(), actual.as_mut_ptr(), loaded);
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld1q_gather_u64base_index_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(1usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut addresses = [0u64; 32usize];
            for block in 0..blocks {
                addresses[2 * block] =
                    storage.as_ptr().add(guard + (blocks - 1 - block) * 16) as u64;
                addresses[2 * block + 1] = storage.as_ptr().add(guard) as u64;
            }
            let addresses = svld1_u64(svptrue_b64(), addresses.as_ptr());
            let loaded = svld1q_gather_u64base_index_bf16(pg, addresses, displacement as i64);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(svptrue_b16(), actual.as_mut_ptr(), loaded);
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld1q_gather_u64base_offset_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(1usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut addresses = [0u64; 32usize];
            for block in 0..blocks {
                addresses[2 * block] =
                    storage.as_ptr().add(guard + (blocks - 1 - block) * 16) as u64;
                addresses[2 * block + 1] = storage.as_ptr().add(guard) as u64;
            }
            let addresses = svld1_u64(svptrue_b64(), addresses.as_ptr());
            let loaded =
                svld1q_gather_u64base_offset_bf16(pg, addresses, (displacement * 2) as i64);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(svptrue_b16(), actual.as_mut_ptr(), loaded);
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld1q_gather_u64index_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(1usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut offsets = [0 as u64; 32usize];
            for block in 0..blocks {
                offsets[2 * block] = ((((blocks - 1 - block) * 16) as isize + shift
                    - (0usize) as isize) as u64)
                    .wrapping_mul(1isize as u64);
            }
            let offsets = svld1_u64(svptrue_b64(), offsets.as_ptr());
            let loaded = svld1q_gather_u64index_bf16(pg, base, offsets);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(svptrue_b16(), actual.as_mut_ptr(), loaded);
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld1q_gather_u64offset_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(1usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut offsets = [0 as u64; 32usize];
            for block in 0..blocks {
                offsets[2 * block] = ((((blocks - 1 - block) * 16) as isize + shift
                    - (0usize) as isize) as u64)
                    .wrapping_mul(2isize as u64);
            }
            let offsets = svld1_u64(svptrue_b64(), offsets.as_ptr());
            let loaded = svld1q_gather_u64offset_bf16(pg, base, offsets);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(svptrue_b16(), actual.as_mut_ptr(), loaded);
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld2q_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(2usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let loaded = svld2q_bf16(pg, base);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget2_bf16::<0i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 2usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 1usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget2_bf16::<1i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 2usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld2q_vnum_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement * len as isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(2usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let loaded = svld2q_vnum_bf16(pg, base, displacement as i64);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget2_bf16::<0i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 2usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 1usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget2_bf16::<1i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 2usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld3q_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(3usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let loaded = svld3q_bf16(pg, base);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget3_bf16::<0i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 1usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget3_bf16::<1i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 2usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget3_bf16::<2i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld3q_vnum_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement * len as isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(3usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let loaded = svld3q_vnum_bf16(pg, base, displacement as i64);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget3_bf16::<0i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 1usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget3_bf16::<1i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 2usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget3_bf16::<2i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld4q_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(4usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let loaded = svld4q_bf16(pg, base);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<0i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 1usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<1i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 2usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<2i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 3usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<3i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svld4q_vnum_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement * len as isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage = (0..(4usize + 6) * len + 64)
                .map(|i| bfloat16_t::from_bits((i as u16).wrapping_mul(37).wrapping_add(0x1200)))
                .collect::<Vec<_>>();
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let loaded = svld4q_vnum_bf16(pg, base, displacement as i64);
            let component = 0usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<0i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 1usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<1i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 2usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<2i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
            let component = 3usize;
            let mut actual = [bfloat16_t::from_bits(0xffff); 128usize];
            svst1_bf16(
                svptrue_b16(),
                actual.as_mut_ptr(),
                svget4_bf16::<3i32>(loaded),
            );
            for block in 0..blocks {
                for lane in 0..8usize {
                    let expected = if block < active {
                        storage[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize]
                            .to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[block * 8 + lane].to_bits(),
                        expected,
                        "block={block}, lane={lane}, active={active}, displacement={displacement}"
                    );
                }
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_s64index_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + blocks * 16);
            let mut offsets = [0 as i64; 32usize];
            for block in 0..blocks {
                offsets[2 * block] = ((((blocks - 1 - block) * 16) as isize + shift
                    - (blocks * 16) as isize) as i64)
                    .wrapping_mul(1isize as i64);
            }
            let offsets = svld1_s64(svptrue_b64(), offsets.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_s64index_bf16(pg, base, offsets, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_u64index_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut offsets = [0 as u64; 32usize];
            for block in 0..blocks {
                offsets[2 * block] = ((((blocks - 1 - block) * 16) as isize + shift
                    - (0usize) as isize) as u64)
                    .wrapping_mul(1isize as u64);
            }
            let offsets = svld1_u64(svptrue_b64(), offsets.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_u64index_bf16(pg, base, offsets, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_s64offset_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + blocks * 16);
            let mut offsets = [0 as i64; 32usize];
            for block in 0..blocks {
                offsets[2 * block] = ((((blocks - 1 - block) * 16) as isize + shift
                    - (blocks * 16) as isize) as i64)
                    .wrapping_mul(2isize as i64);
            }
            let offsets = svld1_s64(svptrue_b64(), offsets.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_s64offset_bf16(pg, base, offsets, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_u64offset_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut offsets = [0 as u64; 32usize];
            for block in 0..blocks {
                offsets[2 * block] = ((((blocks - 1 - block) * 16) as isize + shift
                    - (0usize) as isize) as u64)
                    .wrapping_mul(2isize as u64);
            }
            let offsets = svld1_u64(svptrue_b64(), offsets.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_u64offset_bf16(pg, base, offsets, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_u64base_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = 0isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut addresses = [0u64; 32usize];
            for block in 0..blocks {
                addresses[2 * block] =
                    storage.as_ptr().add(guard + (blocks - 1 - block) * 16) as u64;
                addresses[2 * block + 1] = storage.as_ptr().add(guard) as u64;
            }
            let addresses = svld1_u64(svptrue_b64(), addresses.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_u64base_bf16(pg, addresses, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_u64base_index_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut addresses = [0u64; 32usize];
            for block in 0..blocks {
                addresses[2 * block] =
                    storage.as_ptr().add(guard + (blocks - 1 - block) * 16) as u64;
                addresses[2 * block + 1] = storage.as_ptr().add(guard) as u64;
            }
            let addresses = svld1_u64(svptrue_b64(), addresses.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_u64base_index_bf16(pg, addresses, displacement as i64, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst1q_scatter_u64base_offset_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (1usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let mut addresses = [0u64; 32usize];
            for block in 0..blocks {
                addresses[2 * block] =
                    storage.as_ptr().add(guard + (blocks - 1 - block) * 16) as u64;
                addresses[2 * block + 1] = storage.as_ptr().add(guard) as u64;
            }
            let addresses = svld1_u64(svptrue_b64(), addresses.as_ptr());
            let input: Vec<_> = (0..1usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len));
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..1usize {
                    for lane in 0..8usize {
                        expected[((guard + (blocks - 1 - block) * 16) as isize
                            + shift
                            + lane as isize) as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst1q_scatter_u64base_offset_bf16(pg, addresses, (displacement * 2) as i64, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst2q_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (2usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let input: Vec<_> = (0..2usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svcreate2_bf16(
                svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(1usize * len)),
            );
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..2usize {
                    for lane in 0..8usize {
                        expected[(guard as isize
                            + shift
                            + ((block * 2usize + component) * 8 + lane) as isize)
                            as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst2q_bf16(pg, base, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst2q_vnum_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement * len as isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (2usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let input: Vec<_> = (0..2usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svcreate2_bf16(
                svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(1usize * len)),
            );
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..2usize {
                    for lane in 0..8usize {
                        expected[(guard as isize
                            + shift
                            + ((block * 2usize + component) * 8 + lane) as isize)
                            as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst2q_vnum_bf16(pg, base, displacement as i64, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst3q_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (3usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let input: Vec<_> = (0..3usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svcreate3_bf16(
                svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(1usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(2usize * len)),
            );
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..3usize {
                    for lane in 0..8usize {
                        expected[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst3q_bf16(pg, base, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst3q_vnum_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement * len as isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (3usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let input: Vec<_> = (0..3usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svcreate3_bf16(
                svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(1usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(2usize * len)),
            );
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..3usize {
                    for lane in 0..8usize {
                        expected[(guard as isize
                            + shift
                            + ((block * 3usize + component) * 8 + lane) as isize)
                            as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst3q_vnum_bf16(pg, base, displacement as i64, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst4q_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [0isize] {
        let shift = displacement;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (4usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let input: Vec<_> = (0..4usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svcreate4_bf16(
                svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(1usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(2usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(3usize * len)),
            );
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..4usize {
                    for lane in 0..8usize {
                        expected[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst4q_bf16(pg, base, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
#[cfg(target_has_reliable_f16b)]
#[cfg(not(target_env = "msvc"))]
#[simd_test(enable = "sve,sve2,sve2p1,bf16")]
unsafe fn test_svst4q_vnum_bf16() {
    let len = svcnth() as usize;
    let blocks = len / 8;
    let guard = 2 * len + 16;
    for displacement in [-1isize, 0, 1] {
        let shift = displacement * len as isize;
        for active in 0..=blocks {
            let pg = svwhilelt_b8_u64(0, (active * 16) as u64);
            let mut storage =
                std :: vec ! [bfloat16_t :: from_bits (0xdead) ; (4usize + 6) * len + 64];
            let base = storage.as_mut_ptr().add(guard + 0usize);
            let input: Vec<_> = (0..4usize * len)
                .map(|i| bfloat16_t::from_bits((i + 1) as u16))
                .collect();
            let data = svcreate4_bf16(
                svld1_bf16(svptrue_b16(), input.as_ptr().add(0usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(1usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(2usize * len)),
                svld1_bf16(svptrue_b16(), input.as_ptr().add(3usize * len)),
            );
            let mut expected = storage.clone();
            for block in 0..active {
                for component in 0..4usize {
                    for lane in 0..8usize {
                        expected[(guard as isize
                            + shift
                            + ((block * 4usize + component) * 8 + lane) as isize)
                            as usize] = input[component * len + block * 8 + lane];
                    }
                }
            }
            svst4q_vnum_bf16(pg, base, displacement as i64, data);
            for (i, (actual, expected)) in storage.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "memory element {i}, active={active}, displacement={displacement}"
                );
            }
        }
    }
}
