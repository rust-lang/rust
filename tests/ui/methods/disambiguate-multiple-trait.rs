#![feature(associated_type_defaults)]

trait A {
    type Type = ();
    const CONST: usize = 1; //~ NOTE candidate #1
    //~^ NOTE: the associated item is provided by the trait here
    fn foo(&self) {} //~ NOTE candidate #1
    //~^ NOTE: the associated item is provided by the trait here
}

trait B {
    type Type = ();
    const CONST: usize = 2; //~ NOTE candidate #2
    //~^ NOTE: the associated item is provided by the trait here
    fn foo(&self) {} //~ NOTE candidate #2
    //~^ NOTE: the associated item is provided by the trait here
}

#[derive(Debug)]
struct S;

impl<T: std::fmt::Debug> A for T {}
//~^ NOTE: the trait is implemented for the type here
//~| NOTE: the trait is implemented for the type here

impl<T: std::fmt::Debug> B for T {}
//~^ NOTE: the trait is implemented for the type here
//~| NOTE: the trait is implemented for the type here

fn main() {
    let s = S;
    S::foo(&s); //~ ERROR multiple applicable items in scope
    //~^ NOTE multiple `foo` found
    //~| HELP use fully-qualified syntax
    let _ = S::CONST; //~ ERROR multiple applicable items in scope
    //~^ NOTE multiple `CONST` found
    //~| HELP use fully-qualified syntax
    let _: S::Type; //~ ERROR ambiguous associated type
    //~^ HELP use fully-qualified syntax
}
