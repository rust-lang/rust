//@ compile-flags: -Cdebuginfo=2 -Clink-dead-code --emit link
//@ known-bug: rust-lang/rust#155938
//@ failure-status: 101
//@ dont-check-compiler-stderr

#![feature(view_types)]

use std::view::view_type;

struct Foo {
    a: (),
}

fn f(foo: &view_type!(Foo.{ a })) {}

fn main() {}
