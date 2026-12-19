//@ edition:2018
//@ aux-build: remove-extern-crate.rs

//! Note: This test was originally a test of fixing `unused_extern_crates` also removing the
//! malformed `cfg_attr`. However, we no longer emit those unused warnings, so this test is no
//! longer a run-rustfix test and merely errors. In the event that the warnings start being
//! emitted again, this test should be reverted to run-rustfix.

#![warn(rust_2018_idioms)]

#[cfg_attr(test, "macro_use")] //~ ERROR expected
extern crate remove_extern_crate as foo;
extern crate core;

mod another {
    #[cfg_attr(test)] //~ ERROR expected
    extern crate remove_extern_crate as foo;
    extern crate core;
}

fn main() {}
