//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Marker<const N: usize> {}
impl<const N: usize, F: Fn([u32; N])> Marker<N> for F {}

fn register(_: impl Marker<4>) {}

fn main() {
    register(|x| x[0].reverse_bits());
    //~^ ERROR type annotations needed
}
