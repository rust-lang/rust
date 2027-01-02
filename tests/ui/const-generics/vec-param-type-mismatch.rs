//! Regression test for <https://github.com/rust-lang/rust/issues/167478>.

//@ edition: 2024
//@ normalize-stderr: "0..=9223372036854775807" -> "0..=2147483647"
//@ compile-flags: -Znext-solver=globally

#![feature(
    gca_min_const_items,
    gca_macroless_args,
    gca_const_items,
    generic_const_items
)]

const VEC: Vec<i32> = Vec::new();
const ADD1<const N: usize>: usize = N;

fn main() {
    let _: [(); ADD1::<{ VEC }>] = [()];
    //~^ ERROR: type mismatch resolving
    //~| ERROR: the type
}
