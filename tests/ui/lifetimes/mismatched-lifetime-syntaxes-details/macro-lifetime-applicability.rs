//! Regression test for <https://github.com/rust-lang/rust/issues/166635>
//! Check that the applicability of lifetime suggestions from macros is not `MachineApplicable`.
//@ run-rustfix
//@ rustfix-only-machine-applicable
//@ check-pass

#![allow(unused)]

struct Wrap<'a>(&'a u8);

macro_rules! out {
    () => {
        Wrap
        //~^ WARN hiding a lifetime that's named elsewhere is confusing
        //~| WARN hiding a lifetime that's named elsewhere is confusing
    };
}

fn macro_lifetime_applicability_a<'a>(x: &'a u8) -> out!() {
    Wrap(x)
}

fn macro_lifetime_applicability_b<'b>(x: &'b u8) -> out!() {
    Wrap(x)
}

fn non_macro_lifetime_applicability<'a>(x: &'a u8) -> Wrap {
    //~^ WARN hiding a lifetime that's named elsewhere is confusing
    Wrap(x)
}

fn main() {}
