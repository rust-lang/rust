//@ edition:2018
//@ aux-build:remove-extern-crate.rs
//@ check-pass

#![feature(rustc_private)]
#![warn(rust_2018_idioms)]

extern crate remove_extern_crate as c;

#[allow(unused_imports)]
use c::foo;

fn main() {}
