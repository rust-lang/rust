//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Marker {}

impl<F: Fn(&u32) -> &u32> Marker for F {}

fn register(_: impl Marker) {}

fn main() {
    register(|x: &'_ u32| x);
    register(|x| -> &'_ u32 { x });
}
