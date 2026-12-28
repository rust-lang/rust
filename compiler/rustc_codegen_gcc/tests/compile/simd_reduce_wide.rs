//@ memory-limit: 1G
// Compiler:

// Each step of a reduction uses the result of the previous one several times. A backend that
// duplicates that expression instead of storing it runs out of memory for this many lanes.

#![feature(portable_simd)]
#![crate_type = "lib"]

use std::simd::prelude::*;

pub fn reduce_max(vector: &u8x64) -> u8 {
    vector.reduce_max()
}

pub fn reduce_sum(vector: &u8x64) -> u8 {
    vector.reduce_sum()
}
