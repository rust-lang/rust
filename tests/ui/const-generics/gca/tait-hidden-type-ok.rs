//@ check-pass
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

type Opaque<U> = impl Sized;

// `T` is the 2nd param of the fn but the 1st of `Opaque`, so the
// const's args must actually be remapped (not just copied).
#[define_opaque(Opaque)]
fn define_with_remapped_param<A, T>() -> Opaque<T> {
    [0u8; gca!(<T as Trait>::CONST)]
}

fn main() {
    let _ = define_with_remapped_param::<u8, u16>();
}
