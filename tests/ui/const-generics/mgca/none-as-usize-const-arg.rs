//@ compile-flags: -Znext-solver=coherence
// Regression test for https://github.com/rust-lang/rust/issues/150969

#![feature(generic_const_exprs)]
#![feature(gca_min_const_items)]
#![feature(min_adt_const_params)]
#![feature(gca_adts)]

use std::gca;

fn pass_enum<const N: usize, const M: usize = const { N }> {
    //~^ ERROR: missing parameters for function definition
    //~| ERROR: defaults for generic parameters are not allowed here
    //~| ERROR: overly complex generic constant
    pass_enum::<{ gca!(None) }>
    //~^ ERROR: missing generics for enum `Option` [E0107]
}

fn main() {}
