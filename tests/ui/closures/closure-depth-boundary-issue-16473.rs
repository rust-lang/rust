//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![recursion_limit = "4"]

// `A -> B -> C -> D -> Fn` has 5 traits/impl edges. With this recursion limit
// the exact chain is solver-dependent: old solver reports overflow for the
// surrounding impl obligations, while next-solver reaches the callable bound.
trait A {}
trait B {}
trait C {}
trait D {}

impl<T: B> A for T {} //[old]~ ERROR overflow evaluating the requirement
impl<T: C> B for T {}
impl<T: D> C for T {}
impl<T: Fn(u32) -> u32> D for T {}

fn register_exact(_: impl A) {} //[old]~ ERROR overflow evaluating the requirement

trait E {}
trait F {}
trait G {}
trait H {}
trait I {}

impl<T: F> E for T {} //[old]~ ERROR overflow evaluating the requirement
impl<T: G> F for T {} //[old]~ ERROR overflow evaluating the requirement
impl<T: H> G for T {}
impl<T: I> H for T {}
impl<T: Fn(u32) -> u32> I for T {}

fn register_over(_: impl E) {} //[old]~ ERROR overflow evaluating the requirement

fn main() {
    register_exact(|x| x.reverse_bits());
    register_over(|x| x.reverse_bits());
    //[next]~^ ERROR type annotations needed
    //[next]~| WARN overflow evaluating the requirement
    //[next]~| WARN this was previously accepted
}
