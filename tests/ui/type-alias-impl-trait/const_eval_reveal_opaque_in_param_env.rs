//@ edition: 2024
//@ compile-flags: -Znext-solver -Zdisable-fast-paths

// Test whether we mark the rigid alias in hir typeck non-rigid in const eval
// where we reveal all hidden types with `PostAnalysis` typing mode.
// Now this Error is not clear(E0284) because users may not understand the diagnonstics message

#![feature(type_alias_impl_trait)]
type Tait<T> = impl Sized;
#[define_opaque(Tait)]
fn foo<T>(x: T) -> Tait<T> {
    x
}

trait Trait {
    type Assoc;
}

fn bar<T>() -> [u8; 4]
where
    T: Trait,
    Tait<T>: Trait<Assoc = u32>,
{
    [0; std::mem::size_of::<<T as Trait>::Assoc>()]
    //~^ ERROR: type annotations needed
}

fn main() {}
