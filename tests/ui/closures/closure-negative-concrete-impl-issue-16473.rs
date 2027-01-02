//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![feature(negative_impls)]

trait Marker {}
impl<F: Fn(u32) -> u32> Marker for F {}
impl !Marker for u8 {}

fn register(_: impl Marker) {}

fn main() {
    register(|x| x.reverse_bits());
}
