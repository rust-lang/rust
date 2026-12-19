//@ compile-flags: -Znext-solver
// Regression test for <https://github.com/rust-lang/rust/issues/165137>
#![feature(gca_min_const_items, gca_const_items, type_alias_impl_trait)]

use std::gca;

trait Trait {
    const CONST: usize;
}

impl<T> Trait for T {
    const CONST: usize = 0;
}

type Opaque = impl Sized;

#[define_opaque(Opaque)]
fn define_with_unused_param<T>() {
    let _: Opaque = [0u8; gca!(<T as Trait>::CONST)];
    //~^ ERROR: type parameter `T` is part of concrete type but not used in parameter
    //~| ERROR: type parameter `T` is part of concrete type but not used in parameter
}

fn main() {}
