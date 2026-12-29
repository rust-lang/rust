//@ aux-build:foreign-sealed-trait-aux.rs

extern crate foreign_sealed_trait_aux as aux;

struct S;
impl aux::Sealed for S {} //~ ERROR the trait bound
impl aux::NotSealed for S {} //~ ERROR the trait bound

fn main() {}
