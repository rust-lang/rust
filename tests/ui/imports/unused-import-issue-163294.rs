//@ edition: 2015

#![deny(unused_imports)]

pub use core as _;
//~^ ERROR unresolved import `core`

fn main() {}
