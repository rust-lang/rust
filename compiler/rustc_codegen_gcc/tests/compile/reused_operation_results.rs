//@ memory-limit: 1G
// Compiler:

// Every step uses the previous result twice. A backend that duplicates that expression instead of
// storing it makes the code grow exponentially and runs out of memory.

#![feature(core_intrinsics)]
#![allow(internal_features)]
#![crate_type = "lib"]

use std::intrinsics::{unchecked_div, unchecked_rem, unchecked_shr};

macro_rules! repeat_24_times {
    ($step:stmt) => {
        repeat_8_times!($step);
        repeat_8_times!($step);
        repeat_8_times!($step);
    };
}

macro_rules! repeat_8_times {
    ($step:stmt) => {
        $step $step $step $step $step $step $step $step
    };
}

// Without `inline(never)`, an optimized build would not compile these small public functions.
macro_rules! chains {
    ($($name:ident($value:ident: $typ:ty, $other:ident) => $step:expr;)*) => {
        $(
            #[inline(never)]
            pub fn $name($value: $typ, $other: $typ) -> $typ {
                repeat_24_times!(let $value = $step);
                $value
            }
        )*
    };
}

chains! {
    xor_and_shift_right(value: u64, other) => value ^ (value >> 3) ^ other;
    xor_and_shift_left(value: u64, other) => value ^ (value << 3) ^ other;
    xor_and_arithmetic_shift(value: i64, other) => value ^ (value >> 3) ^ other;
    and_or(value: u64, other) => (value & other) | (value >> 3);
    not(value: u64, _other) => !value ^ (value >> 3);
    negation(value: i64, _other) => -value ^ (value >> 3);
    comparison(value: u64, other) => ((value < other) as u64) ^ (value >> 3);
    float_remainder(value: f64, other) => (value % other) % value;
    xor_and_shift_128(value: u128, other) => value ^ (value >> 3) ^ other;
}

// Without `optimize(none)`, an optimized build would fold the floats before the backend sees them.
macro_rules! constant_chains {
    ($($name:ident($value:ident: $typ:ty = $constant:expr) => $step:expr;)*) => {
        $(
            #[optimize(none)]
            #[inline(never)]
            pub unsafe fn $name() -> $typ {
                let $value = $constant;
                repeat_24_times!(let $value = $step);
                $value
            }
        )*
    };
}

// GCC does not fold these initial values, although they are operations on constants.
constant_chains! {
    division_by_zero(value: u64 = unsafe { unchecked_div(1_u64, 0) }) => value ^ (value >> 3);
    remainder_by_zero(value: u64 = unsafe { unchecked_rem(1_u64, 0) }) => value ^ (value >> 3);
    shift_by_negative_amount(value: i32 = unsafe { unchecked_shr(77_i32, -5_i32) }) =>
        value ^ (value >> 3);
    float_product(value: f32 = 1_i32 as f32 * 3_i32 as f32) => value * value - value;
}
