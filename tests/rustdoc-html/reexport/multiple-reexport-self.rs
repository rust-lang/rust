// Regression test for <https://github.com/rust-lang/rust/issues/167509>.
// Tests that having multiple `::{self}` reexports from extern crates doesn't
// result in colliding module paths.

//@ aux-build: multiple-reexport-self.rs
#![crate_name = "foo"]

extern crate multiple_reexport_self as dep;

//@ has foo/index.html

//@ has foo/struct.Foo.html
//@ has foo/struct.Bar.html
//@ !has foo/struct.self.html

//@ has foo/mod_one/index.html
//@ has foo/mod_two/index.html
//@ !has foo/self/index.html
pub use dep::mod_one::{self, Foo};
pub use dep::mod_two::{self, Bar};
