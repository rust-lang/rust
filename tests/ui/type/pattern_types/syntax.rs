//@ edition:future
//@ check-pass
//@ compile-flags: -Z unstable-options
#![feature(pattern_types_syntax, pattern_types, pattern_type_range_trait, const_trait_impl)]
#![allow(nonstandard_style)]
#![allow(incomplete_features)]

use std::pat::pattern_type;

macro_rules! nz { ($t:ty) => { $t is 1.. }; }

macro_rules! ty_pipe_expr {
    ($t:ty | $e:expr) => {
        let _: $t = $e;
    };
}

fn main() {
    let _: i32 is 1.. = 2;
    let _: *const u8 is !null;
    let _: i8 is (..0 | 1..) = 1;
    {
        struct is;
        let _: is = is;
    }
    {
        let is = 1;
        let _ = is;
    }
    let _: pattern_type!(u32 is 1..);
    let _ = |x: u32 is 0..10| x;
    let _: fn() -> u32 is 1..;
    let _: nz!(u32) = 1;
    ty_pipe_expr!(u32 is 1.. | 1);
    let _: &(dyn Fn() -> u32 is 1.. + Send);
}
