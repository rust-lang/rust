//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

#![feature(specialization)]
#![allow(incomplete_features)]

// Specialization permits both impls without making Handler a marker trait.
trait Handler {}
impl<F: FnMut(u32) -> u32> Handler for F {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    register(|x| x.reverse_bits());
}
