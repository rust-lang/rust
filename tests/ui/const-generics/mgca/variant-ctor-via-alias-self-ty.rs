// Regression test for https://github.com/rust-lang/rust/issues/167481

//@ check-pass

#![feature(adt_const_params)]
#![feature(gca_adts)]
#![feature(gca_macroless_args)]
#![feature(gca_min_const_items)]

use std::marker::ConstParamTy;

trait Trait {
    type Assoc;
}

impl Trait for () {
    type Assoc = E;
}

#[derive(PartialEq, Eq, ConstParamTy)]
enum E {
    A,
    B { x: u32 },
}

type Alias = <() as Trait>::Assoc;

fn f<const N: E>() {}

fn main() {
    f::<{ Alias::A }>();
    f::<{ Alias::B { x: 0 } }>();
}
