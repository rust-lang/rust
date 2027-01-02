//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    register(|x| -> _ { x.reverse_bits() });
}
