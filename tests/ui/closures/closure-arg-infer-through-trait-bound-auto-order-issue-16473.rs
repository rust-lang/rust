//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn auto_first(_: impl Send + Handler) {}
fn auto_last(_: impl Handler + Send) {}

fn main() {
    auto_first(|x| x.reverse_bits());
    auto_last(|x| x.reverse_bits());
}
