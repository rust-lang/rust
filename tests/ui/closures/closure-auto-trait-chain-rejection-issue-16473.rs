//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(auto_traits)]

unsafe auto trait Step {}
trait Marker {}

impl<F: Step> Marker for F {}

fn register(_: impl Marker) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
