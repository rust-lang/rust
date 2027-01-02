//@ revisions: e2024 future
//@ [e2024] edition:2024
//@ [future] edition:future
//@ [future] compile-flags: -Zunstable-options
//@ [future] check-pass

#![feature(pattern_types_syntax)]
#![allow(incomplete_features)]

type T = u32 is 1..;
//[e2024]~^ ERROR expected one of `!`, `(`, `+`, `::`, `;`, `<`, or `where`, found `is`

fn main() {}
