//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] known-bug: unknown
//@[old] run-pass
//@[next] compile-flags: -Znext-solver
//@[next] known-bug: trait-system-refactor-initiative#314
//@[next] failure-status: 101
//@[next] dont-check-compiler-stderr
//@[next] build-fail

#![feature(view_types)]
#![allow(unused)]

use std::view::view_type;

struct S {
    foo: (),
    bar: (),
}

// The outermost fields are supersets of the innermost views, we expect this to trigger an error.
fn f(_: &view_type!(view_type!(S.{}).{ foo })) {}
fn g(_: &view_type!(view_type!(S.{ foo }).{ bar })) {}
fn h(_: &view_type!(view_type!(view_type!(S.{ foo }).{}).{ foo })) {}

fn main() {}
