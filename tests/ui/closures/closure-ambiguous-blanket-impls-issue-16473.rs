//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(marker_trait_attr)]

// Marker traits allow overlapping impls.
#[marker]
trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}
impl<F: FnMut(u16) -> u16> Handler for F {}

fn register(_: impl Handler) {}

trait First {}
trait Second {}
impl<F: Fn(u32) -> u32> First for F {}
impl<F: Fn(u64) -> u64> Second for F {}

fn both(_: impl First + Second) {}

fn different_bounds() {
    both(|x| x.reverse_bits()); //~ ERROR type annotations needed
}

fn main() {
    register(|x| x.reverse_bits()); //~ ERROR type annotations needed
}
