//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(marker_trait_attr)]

#[marker]
trait Handler {}
impl<F: Fn(u32) -> u16> Handler for F {}
impl<F: FnMut(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    // Neither candidate should determine the type of the integer literal.
    register(|_| 0); //~ ERROR the trait bound

    // Only the Fn candidate returns u16, but the capture requires FnMut.
    let mut n = 0;
    register(|x| {
        //[old]~^ ERROR expected a closure that implements the `Fn` trait
        //[next]~^^ ERROR the trait bound
        n += 1;
        x.reverse_bits() as u16
    });
}
