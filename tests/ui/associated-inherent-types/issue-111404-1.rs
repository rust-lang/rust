//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ [old] compile-flags: -Znext-solver=coherence
//@ [next] compile-flags: -Znext-solver

#![feature(inherent_associated_types)]
#![allow(incomplete_features)]

struct Foo<T>(T);

impl<'a> Foo<fn(&'a ())> {
    type Assoc = &'a ();
}

fn bar(_: fn(Foo<for<'b> fn(Foo<fn(&'b ())>::Assoc)>::Assoc)) {}
//[old]~^ ERROR mismatched types [E0308]
//[old]~| ERROR mismatched types [E0308]
//[old]~| ERROR higher-ranked subtype error
//[old]~| ERROR higher-ranked subtype error
//[old]~| ERROR higher-ranked subtype error
//[next]~^^^^^^ ERROR type mismatch resolving

fn main() {}
