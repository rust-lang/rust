//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Handler {}
trait Dispatch {}
impl<F: Dispatch> Handler for F {}
impl<F: Handler> Dispatch for F {}

fn register(_: impl Handler) {}

fn main() {
    register(|x| x.reverse_bits()); //~ ERROR type annotations needed
}
