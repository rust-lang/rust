//! ICE regression test for <https://github.com/rust-lang/rust/issues/152332>.

//@ compile-flags: -Znext-solver=globally

#![feature(transmutability)]
use std::mem::TransmuteFrom;
fn array_like<T, E, const N: usize>()
where
    [E; N]: TransmuteFrom<T>,
{
}

fn main() {
    struct Struct;
    array_like::<Struct, u8, ()>;
    //~^ ERROR: type provided when a constant was expected [E0747]
}
