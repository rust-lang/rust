//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Marker {}
trait HasOutput {
    type Output;
}

impl<F> Marker for F
where
    F: HasOutput<Output = u32>,
{}

fn register(_: impl Marker) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
