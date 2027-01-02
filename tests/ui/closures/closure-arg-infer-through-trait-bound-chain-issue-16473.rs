//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![recursion_limit = "16"]

trait A {}
trait B {}
trait C {}
trait D {}
trait E {}
trait F {}
trait G {}
trait H {}
trait I {}

impl<T: B> A for T {}
impl<T: C> B for T {}
impl<T: D> C for T {}
impl<T: E> D for T {}
impl<T: F> E for T {}
impl<T: G> F for T {}
impl<T: H> G for T {}
impl<T: I> H for T {}
impl<T: Fn(u32) -> u32> I for T {}

fn register(_: impl A) {}

fn main() {
    register(|x| x.reverse_bits());
}
