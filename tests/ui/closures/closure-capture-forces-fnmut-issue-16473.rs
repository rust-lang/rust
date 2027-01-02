//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Marker {}
impl<F: Fn(u32) -> u32> Marker for F {}

fn register(_: impl Marker) {}

fn main() {
    let mut n = 0;
    register(|x| { //~ ERROR expected a closure that implements
        n += 1;
        x.reverse_bits()
    });
}
