//@ compile-flags: -Cdebuginfo=2 -Clink-dead-code --emit link
//@ check-pass

#![feature(view_types)]

use std::view::view_type;

struct Foo {
    a: (),
}

fn f(foo: &view_type!(Foo.{ a })) {}

fn main() {}
