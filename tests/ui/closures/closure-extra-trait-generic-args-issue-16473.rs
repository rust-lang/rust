//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Marker<T> {}
impl<F: Fn(u32) -> u32, T> Marker<T> for F {}

fn register(_: impl Marker<u8>) {}

fn main() {
    register(|x| x.reverse_bits());
    //~^ ERROR type annotations needed
}
