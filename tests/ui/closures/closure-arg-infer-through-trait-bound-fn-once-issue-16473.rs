//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: FnOnce(u32) -> u32> Handler for F {}

struct Registered<F: Handler>(F);
fn requires_fn(_: impl Fn(u32) -> u32) {}

fn main() {
    let offset = 1;
    let registered = Registered(|x| x.reverse_bits() + offset);
    requires_fn(registered.0);
}
