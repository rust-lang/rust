//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Marker {}

// This impl combines a lifetime parameter with a higher-ranked callable bound.
impl<'a, F> Marker for F
where
    F: for<'b> Fn(&'b u32) -> &'b u32,
{}

fn register(_: impl Marker) {}

fn identity(x: &u32) -> &u32 {
    x
}

fn main() {
    register(identity);
}
