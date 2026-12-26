//@ run-rustfix
#![allow(dead_code)]
fn f<Q: Iterator<Item = ()>>(_: impl C<X = ()>) {}
//~^ ERROR: ambiguous associated type `X` in bounds of `C`

trait A { type X; } trait B { type X; }
trait C: A + B {}

fn main() {}
