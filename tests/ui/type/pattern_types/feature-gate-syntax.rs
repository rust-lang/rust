//@ revisions: disabled enabled
//@ edition:future
//@ compile-flags: -Z unstable-options
// gate-test-pattern_types_syntax
//@ [enabled] check-pass
#![cfg_attr(enabled, feature(pattern_types_syntax))]
#![allow(incomplete_features)]

type NonNullU32 = u32 is 1..;
//[disabled]~^ ERROR pattern types as a syntax is experimental
type Percent = u32 is 0..=100;
//[disabled]~^ ERROR pattern types as a syntax is experimental
type Negative = i32 is ..=0;
//[disabled]~^ ERROR pattern types as a syntax is experimental
type Positive = i32 is 0..;
//[disabled]~^ ERROR pattern types as a syntax is experimental

fn main() {}
