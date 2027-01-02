//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Handler {}
impl<F: FnOnce(u32) -> u32> Handler for F {}

struct Registered<F: Handler>(F);

fn main() {
    let offset = 1u16;
    let _ = Registered(|x| x.reverse_bits() + offset);
    //~^ ERROR mismatched types
    //~| ERROR cannot add `u16` to `u32`
}
