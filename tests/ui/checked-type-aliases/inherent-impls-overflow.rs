//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

#![feature(checked_type_aliases)]
#![allow(incomplete_features)]

type Loop = Loop;
//[old]~^ ERROR overflow normalizing the type alias `Loop`
//[next]~^^ ERROR overflow evaluating the requirement `Loop == _`

impl Loop {}
//[old]~^ ERROR overflow normalizing the type alias `Loop`
//[next]~^^ ERROR overflow evaluating the requirement `Loop == _`
//[next]~| ERROR overflow evaluating the requirement `Loop == _`

type Poly0<T> = Poly1<(T,)>;
//[old]~^ ERROR overflow normalizing the type alias `Poly0<
//[next]~^^ ERROR overflow evaluating the requirement
type Poly1<T> = Poly0<(T,)>;
//[old]~^ ERROR  overflow normalizing the type alias `Poly1<
//[next]~^^ ERROR overflow evaluating the requirement

impl Poly0<()> {}
//[old]~^ ERROR overflow normalizing the type alias `Poly1<
//[next]~^^ ERROR overflow evaluating the requirement `Poly0<()> == _`
//[next]~| ERROR overflow evaluating the requirement

fn main() {}
