//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![feature(negative_impls)]

trait Marker {}
trait Chain {}

impl<F: Fn(u32) -> u32> Marker for F {}
impl<T: Marker> Chain for T {}
impl !Marker for u8 {}

// The negative impl is concrete, so it is not a blanket impl in the chain
// and does not interfere with closure signature inference.
fn register(_: impl Chain) {}

fn main() {
    register(|x| x.reverse_bits());
}
