//@ known-bug: rust-lang/rust#155938
//@ failure-status: 101
//@ dont-check-compiler-stderr

#![feature(view_types)]

use std::view::view_type;

struct A {
    b: (),
    c: (),
}

fn identity(a: &view_type!(A.{})) {
    a
}

fn main() {}
