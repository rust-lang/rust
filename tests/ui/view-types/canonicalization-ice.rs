//@ compile-flags: -Znext-solver=globally
//@ run-pass

#![feature(view_types)]

use std::marker::PhantomData;
use std::view::view_type;

struct A<'a>(PhantomData<&'a usize>);

fn assert_sized<T>() {}

fn main() {
    assert_sized::<&view_type!(A.{})>();
}
