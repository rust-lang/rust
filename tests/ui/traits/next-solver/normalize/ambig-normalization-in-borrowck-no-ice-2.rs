//@ compile-flags: -Znext-solver

// Regression test for <https://github.com/rust-lang/rust/issues/166461>

#![feature(type_alias_impl_trait)]

use std::fmt::Debug;

type Foo = impl Debug;

struct Bar(Foo);

#[define_opaque(Foo)]
fn define() -> Bar {
    Bar(42)
}

#[define_opaque(Foo)]
fn define2() {
    Bar(42)
    //~^ ERROR: mismatched types
}

fn main() {}
