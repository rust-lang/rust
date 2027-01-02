//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

struct Other;
impl Handler for Other {}

fn register(_: impl Handler) {}

fn main() {
    register(Other);
    register(|x| x.reverse_bits());
}
