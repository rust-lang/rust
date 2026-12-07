//@ compile-flags: -Znext-solver
//~^ ERROR overflow evaluating the requirement `Opaque<X> == _`

// Regression test for <https://github.com/rust-lang/rust/issues/150989>.
// Previously hung in the next trait solver due to recursive trait obligations
// involving a type alias impl trait (fixed by #162223).

#![feature(type_alias_impl_trait)]

use std::fmt::Display;

type Opaque<X: Trait> = impl Sized + 'static;

#[define_opaque(Opaque)]
fn define<X>() -> Opaque<X> {}
//~^ ERROR the trait bound `X: Trait` is not satisfied
//~| ERROR item does not constrain `Opaque::{opaque#0}`

trait Trait {
    type Assoc: Display;
}

impl<'a> Trait for Opaque<&'a str> {
    //~^ ERROR the trait bound `&'a str: Trait` is not satisfied
    //~| ERROR the trait bound `&'a str: Trait` is not satisfied
    //~| ERROR the lifetime parameter `'a` is not constrained by the impl trait, self type, or predicates
    type Assoc = &'a str;
}

fn extend<T: Trait + 'static>(s: T::Assoc) -> Box<dyn Display> {
    Box::new(s)
}

fn main() {
    let val = extend::<Opaque<&'_ str>>(&String::from("blah blah blah"));
    println!("{}", val);
}
