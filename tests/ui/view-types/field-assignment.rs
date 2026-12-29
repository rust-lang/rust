//@ known-bug: rust-lang/rust#155938
//@ failure-status: 101
//@ dont-check-compiler-stderr
//@ compile-flags: --emit link

#![feature(view_types)]

use std::view::view_projection;

struct Cat {
    name: &'static str,
    age: u8,
}

fn main() {
    let mut c = Cat { name: "jazz", age: 2 };
    let c = &mut view_projection!(c.{ name, age });
    c.name = "Jazz";
    c.age += 1;
}
