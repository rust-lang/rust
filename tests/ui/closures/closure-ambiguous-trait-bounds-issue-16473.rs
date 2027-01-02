//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Marker {}
trait Output {
    type Out;
}

// This exercises competing trait bounds: `Output` and `Fn` cannot provide
// a unique closure signature hint.
impl<F: Output> Marker for F
where
    F: Fn(u32) -> F::Out,
{}

fn register(_: impl Marker) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
