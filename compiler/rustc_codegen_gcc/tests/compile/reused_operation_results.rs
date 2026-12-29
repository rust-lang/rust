//@ memory-limit: 1G
// Compiler:

// Every step uses the previous result twice. A backend that duplicates that expression instead of
// storing it makes the code grow exponentially and runs out of memory.

#![crate_type = "lib"]

macro_rules! repeat_24_times {
    ($step:stmt) => {
        repeat_8_times!($step);
        repeat_8_times!($step);
        repeat_8_times!($step);
    };
}

macro_rules! repeat_8_times {
    ($step:stmt) => {
        $step; $step; $step; $step; $step; $step; $step; $step;
    };
}

macro_rules! chains {
    ($($name:ident($value:ident: $typ:ty, $other:ident) => $step:expr;)*) => {
        $(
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
    not(value: u64, other) => !value ^ (value >> 3);
    negation(value: i64, other) => -value ^ (value >> 3);
    comparison(value: u64, other) => ((value < other) as u64) ^ (value >> 3);
    float_remainder(value: f64, other) => (value % other) % value;
    xor_and_shift_128(value: u128, other) => value ^ (value >> 3) ^ other;
}
