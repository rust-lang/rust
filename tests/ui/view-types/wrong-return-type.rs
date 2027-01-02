#![feature(view_types)]

use std::view::view_type;

struct Foo;
fn obviously_wrong_return_ty() -> view_type!(Foo.{}) {}
//~^ ERROR the size for values of type `view_type!(Foo.{})` cannot be known at compilation time
//~| ERROR mismatched types

fn main() {}
