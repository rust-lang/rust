//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![recursion_limit = "8"]

trait A {}
trait B {}
trait C {}
trait D {}
trait E {}
trait F {}
trait G {}
trait H {}
trait I {}

impl<T: B> A for T {} //[old]~ ERROR overflow evaluating the requirement
impl<T: C> B for T {} //[old]~ ERROR overflow evaluating the requirement
impl<T: D> C for T {}
impl<T: E> D for T {}
impl<T: F> E for T {}
impl<T: G> F for T {}
impl<T: H> G for T {}
impl<T: I> H for T {}
impl<T: Fn(u32) -> u32> I for T {}

fn register(_: impl A) {} //[old]~ ERROR overflow evaluating the requirement

fn main() {
    register(|x| x.reverse_bits());
    //[next]~^ ERROR type annotations needed
    //[next]~| WARN overflow evaluating the requirement
    //[next]~| WARN this was previously accepted
}
