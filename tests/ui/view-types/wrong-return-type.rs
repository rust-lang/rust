//@ known-bug: rust-lang/rust#155938
//@ failure-status: 101
//@ dont-check-compiler-stderr

#![feature(view_types)]

use std::view::view_type;

struct Foo;
fn obviously_wrong_return_ty() -> view_type!(Foo.{}) {}

fn main() {}
