//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}
trait Other {}
impl<F: Fn(u32) -> u32> Other for F {}

fn register(_: impl Handler + Other) {}

fn main() {
    register(|x| x.reverse_bits()); //~ ERROR type annotations needed
}
