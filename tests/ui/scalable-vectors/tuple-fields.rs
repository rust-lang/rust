//@ compile-flags: --crate-type=lib
//@ only-aarch64
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![allow(internal_features)]
#![feature(rustc_attrs)]

// scalable vectors in tuples outside of field types

#[rustc_scalable_vector(2)]
pub struct ScalableVector(i64);

type Alias = (ScalableVector,);
//~^ ERROR: scalable vectors cannot be tuple fields

#[target_feature(enable = "sve")]
fn param(_: (ScalableVector, u8)) {}
//~^ ERROR: scalable vectors cannot be tuple fields

#[target_feature(enable = "sve")]
fn ret() -> Option<(ScalableVector,)> {
    //~^ ERROR: scalable vectors cannot be tuple fields
    None
    //~^ ERROR: scalable vectors cannot be tuple fields
}

fn generic<T>() {}

fn turbofish() {
    generic::<(ScalableVector,)>();
    //~^ ERROR: scalable vectors cannot be tuple fields
    //[next]~| ERROR: scalable vectors cannot be tuple fields
}

trait Trait {
    type Assoc;
}

impl Trait for u8 {
    type Assoc = (ScalableVector,);
    //~^ ERROR: scalable vectors cannot be tuple fields
}
