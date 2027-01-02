//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(marker_trait_attr)]

#[marker]
trait A {}
trait B {}
trait C {}

impl<F: B> A for F {}
impl<F: C> A for F {}
impl<F: Fn(u32) -> u32> B for F {}
impl<F: Fn(u64) -> u64> C for F {}

fn register(_: impl A) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
