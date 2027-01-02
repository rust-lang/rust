//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![feature(specialization)]

trait Marker {}

default impl<F> Marker for F {}

impl<F: Fn(u32) -> u16> Marker for F {
}

fn register(_: impl Marker) {}

fn main() {
    register(|_| 0);
}
