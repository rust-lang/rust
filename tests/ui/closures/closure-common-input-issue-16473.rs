//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![feature(marker_trait_attr)]

#[marker]
trait Handler {}
impl<F: Fn(u32) -> u16> Handler for F {}
impl<F: FnMut(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    register(|x| x.reverse_bits());
    register(|x| x.reverse_bits() as u16);

    let mut n = 0;
    register(|x| {
        n += 1;
        x.reverse_bits()
    });
}
