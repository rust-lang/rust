//@ build-pass

#![feature(view_types)]

use std::view::{view_projection, view_type};

struct Foo {
    a: (),
    b: (),
}

fn view_type_ordering(foo: &view_type!(Foo.{ a, b })) -> &view_type!(Foo.{ b, a }) {
    foo
}

fn view_projection_ordering(foo: &Foo) -> &view_type!(Foo.{ a, b }) {
    &view_projection!(foo.{ b, a })
}

fn main() {}
