//@ needs-rustc-debug-assertions
//! Regression test for #163295
//@ check-pass

#![allow(hidden_glob_reexports)]

mod foo {
    pub struct Foo;
}
#[rustfmt::skip]
use foo::{*};
pub use foo::*;

fn main() {}
