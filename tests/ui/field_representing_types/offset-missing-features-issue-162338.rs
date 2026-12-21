//@ compile-flags: -Znext-solver

#![feature(gca_const_items, gca_min_const_items)]
#![allow(incomplete_features)]

use std::field::{Field, field_of};
//~^ ERROR use of unstable library feature `field_projections`
//~| ERROR use of unstable library feature `field_projections`
use std::gca;

struct Struct {
    b: i64,
}

struct Const<const N: usize>;

fn project_ref() {
    let _: Const<gca!(<field_of!(Struct, b) as Field>::OFFSET)>;
    //~^ ERROR use of unstable library feature `field_projections`
    //~| ERROR use of unstable library feature `field_projections`
}
//~^ ERROR `main` function not found
