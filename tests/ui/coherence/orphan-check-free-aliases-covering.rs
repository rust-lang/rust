// Free alias types cover type parameters if they normalize to a (local) type that covers them.

//@ check-pass
//@ revisions: classic next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[classic] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

//@ aux-crate:foreign=parametrized-trait.rs
//@ edition:2021

#![feature(checked_type_aliases)]
#![allow(incomplete_features)]

type Alias<T> = LocalWrapper<T>;

struct Local;
struct LocalWrapper<T>(T);

impl<T> foreign::Trait1<Local, T> for Alias<T> {}

fn main() {}
