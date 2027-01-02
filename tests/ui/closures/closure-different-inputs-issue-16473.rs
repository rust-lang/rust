//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(marker_trait_attr)]

#[marker]
trait Marker {}
impl<F: Fn(u32) -> u32> Marker for F {}
impl<F: Fn(u64) -> u64> Marker for F {}

fn register(_: impl Marker) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
