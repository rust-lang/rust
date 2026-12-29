// Compiler:
//
// Run-time:
//   status: 0

// Operations on constants give the same results as on values unknown to the compiler, including
// when the result wraps or when the sign matters.

#![feature(core_intrinsics)]
#![allow(internal_features)]

use std::hint::black_box;
use std::intrinsics::{wrapping_add, wrapping_mul, wrapping_sub};

macro_rules! check_operations {
    ($($typ:ty: $left:expr, $right:expr;)*) => {
        $({
            let left: $typ = $left;
            let right: $typ = $right;
            let (unknown_left, unknown_right) = (black_box(left), black_box(right));
            assert_eq!(wrapping_add(left, right), wrapping_add(unknown_left, unknown_right));
            assert_eq!(wrapping_sub(left, right), wrapping_sub(unknown_left, unknown_right));
            assert_eq!(wrapping_mul(left, right), wrapping_mul(unknown_left, unknown_right));
            assert_eq!(left & right, unknown_left & unknown_right);
            assert_eq!(left | right, unknown_left | unknown_right);
            assert_eq!(left ^ right, unknown_left ^ unknown_right);
            assert_eq!(!left, !unknown_left);
            assert_eq!(left << 3u8, unknown_left << black_box(3u8));
            assert_eq!(left >> 3u8, unknown_left >> black_box(3u8));
            assert_eq!(left == right, unknown_left == unknown_right);
            assert_eq!(left != right, unknown_left != unknown_right);
            assert_eq!(left < right, unknown_left < unknown_right);
            assert_eq!(left <= right, unknown_left <= unknown_right);
            assert_eq!(left > right, unknown_left > unknown_right);
            assert_eq!(left >= right, unknown_left >= unknown_right);
            check_casts!(left, unknown_left => u8 i8 u16 i16 u32 i32 u64 i64 usize isize u128 i128);
        })*
    };
}

macro_rules! check_casts {
    ($known:ident, $unknown:ident => $($typ:ty)*) => {
        $(assert_eq!($known as $typ, $unknown as $typ);)*
    };
}

fn main() {
    check_operations! {
        u8: 0xf0, 0x1f;
        i8: i8::MIN, -1;
        u16: 0xff00, 0x01ff;
        i16: i16::MIN, 77;
        u32: 0xffff_0000, 0x0001_ffff;
        i32: i32::MIN, -77;
        u64: 0xffff_ffff_0000_0000, 0x0000_0001_ffff_ffff;
        i64: i64::MIN, 77;
        usize: usize::MAX, 2;
        isize: isize::MIN, -1;
        u128: u128::MAX << 64, (1 << 65) - 1;
        i128: i128::MIN, -77;
        i128: -1, i128::MAX;
        u128: 1 << 64, 1 << 64;
    }

    let known = true;
    let unknown = black_box(known);
    assert_eq!(!known, !unknown);
    assert_eq!(known & false, unknown & black_box(false));
    assert_eq!(known ^ true, unknown ^ black_box(true));
    assert_eq!(known as i8, unknown as i8);
    assert_eq!(known as u128, unknown as u128);
    assert_eq!(known > false, unknown > black_box(false));

    assert_eq!(constant_chain(), 0x1234_566a_aeea_a66a);
}

/// Each step uses the previous constant twice, so a backend that does not fold them never finishes
/// compiling this function.
fn constant_chain() -> u64 {
    macro_rules! repeat_8_times {
        ($step:stmt) => {
            $step;
            $step;
            $step;
            $step;
            $step;
            $step;
            $step;
            $step;
        };
    }

    let value = 0x1234_5678_9abc_def0;
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    value
}
