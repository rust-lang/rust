//@ compile-flags: -Znext-solver
#![feature(type_alias_impl_trait)]

type Ty = impl Sized;

#[define_opaque(Ty)]
fn type_outlives() -> Ty //~ ERROR: unable to write clause in its own define scope
where
    Ty: 'static,
{}

#[define_opaque(Ty)]
fn trait_bound() -> Ty //~ ERROR: unable to write clause in its own define scope
where
    Ty: Send,
{}

fn main() {}
