//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ [current] compile-flags: -Znext-solver=coherence
//@ [next] compile-flags: -Znext-solver

// Regression test for <https://github.com/rust-lang/rust/issues/166482>

#![feature(type_alias_impl_trait)]

trait Foo {}

impl Foo for usize {}

type Tait = impl Foo;
//~^ ERROR: unconstrained opaque type

trait Bar {}

impl<const N: usize> Bar for [(); N] {}

struct DemandConstArgHasTy<T: Bar>(T);

fn boom<const N: Tait>(_: DemandConstArgHasTy<[(); N]>) {}
//~^ ERROR: `Tait` is forbidden as the type of a const generic parameter
//[current]~| ERROR: the constant `N` is not of type `usize`
//[next]~^^^ ERROR: type mismatch resolving `Tait::{opaque#0} == usize`

fn main() {}
