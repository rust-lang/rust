//! Derived from @compiler-errors comment:
//! <https://github.com/rust-lang/rust/pull/107606#discussion_r1094855104>

//@ revisions: e2024 future
//@ [e2024] edition:2024
//@ [future] edition:future
//@ [future] compile-flags: -Zunstable-options
//@ check-pass

#![cfg_attr(future, feature(pattern_types_syntax))]
#![allow(incomplete_features)]

macro_rules! foo {
    ($ty:ty) => {
        1usize
    };
    (() is $pat:pat) => {
        2usize
    };
}

const ARM: usize = foo!(() is 1..);

#[cfg(e2024)]
const _: () = assert!(ARM == 2);

#[cfg(future)]
const _: () = assert!(ARM == 1);

fn main() {}
