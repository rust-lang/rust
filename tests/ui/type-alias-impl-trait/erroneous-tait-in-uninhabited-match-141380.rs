//! Regression test for <https://github.com/rust-lang/rust/issues/141380>.
//! Matching on an enum whose only variant holds an erroneous type alias
//! impl trait used to ICE with "Failed to normalize Alias(Free, ..)".

#![feature(type_alias_impl_trait)]

trait Trait<T> {}
type Alias<P: Trait> = impl Trait<U>;
//~^ ERROR cannot find type `U` in this scope
//~| ERROR missing generics for trait `Trait`
//~| ERROR unconstrained opaque type

pub enum UninhabitedVariants {
    Tuple(Alias),
    //~^ ERROR missing generics for type alias `Alias`
}

fn uwu(x: UninhabitedVariants) {
    match x {}
    //~^ ERROR non-exhaustive patterns
}

fn main() {}
