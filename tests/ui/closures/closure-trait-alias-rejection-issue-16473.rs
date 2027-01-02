//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(trait_alias)]

trait Marker {}
trait Alias = Marker;

impl<F: Fn(u32) -> u32> Marker for F {}

fn register(_: impl Alias) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
