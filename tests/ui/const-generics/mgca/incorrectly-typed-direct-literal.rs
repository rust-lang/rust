//@ compile-flags: -Znext-solver
//! Used to ICE

#![feature(generic_const_items, gca_min_const_items, gca_const_items, inherent_associated_types)]

use std::gca;

const FREE<const A: bool>: bool = A;

struct Impl;
impl Impl {
    const INHERENT<const A: bool>: bool = A;
}

trait Trait {
    const TRAIT<const A: bool>: bool;
}

impl Trait for Impl {
    const TRAIT<const A: bool>: bool = A;
}

struct Struct<const A: bool>;

fn main() {
    let _: Struct<gca!(FREE::<gca!(0u8)>)> = Struct;
    //~^ ERROR: type mismatch resolving
    //~| ERROR: is not well-formed
    let _: Struct<gca!(Impl::INHERENT::<gca!(0u8)>)> = Struct;
    //~^ ERROR: type mismatch resolving
    //~| ERROR: is not well-formed
    let _: Struct<gca!(<Impl as Trait>::TRAIT::<gca!(0u8)>)> = Struct;
    //~^ ERROR: is not of type
    //~| ERROR: is not well-formed
}
