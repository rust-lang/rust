//@ needs-rustc-debug-assertions
//@ check-pass

#![allow(hidden_glob_reexports)]

mod foo {
    pub mod bar {
        pub mod baz {}
        pub mod foobar {}
    }

    pub struct Foo();
}

use foo::bar::foobar::*;
pub use foo::*;
use foo::{Foo, *};

fn main() {}
