//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] run-pass
//@[next] compile-flags: -Znext-solver
//@[next] known-bug: trait-system-refactor-initiative#314
//@[next] failure-status: 101
//@[next] dont-check-compiler-stderr
//@[next] build-fail

#![feature(view_types)]
#![allow(unused)]

use std::view::view_type;

struct Pair(usize, u32);

impl Pair {
    fn foo(self: &mut view_type!(Pair.{ 0, 1 })) {}
    fn bar(_pair: &mut view_type!(Pair.{ 0, 1 })) {}
}

fn main() {}
