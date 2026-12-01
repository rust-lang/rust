//@ needs-rustc-debug-assertions
//@ known-bug: #163295
//@ failure-status: 101

#![allow(hidden_glob_reexports)]

mod foo {
    pub struct Foo;
}
use foo::{*};
pub use foo::*;

fn main() {}
