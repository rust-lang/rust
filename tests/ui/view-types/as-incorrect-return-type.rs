#![feature(view_types)]

use std::view::view_type;

struct A {
    b: (),
    c: (),
}

fn identity(a: &view_type!(A.{})) {
    a
    //~^ ERROR mismatched types
}

fn main() {}
