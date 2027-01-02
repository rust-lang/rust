//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Marker {}

// The impl is rejected by blanket_impl_hint's `generics_of(...).count() != 1`
// guard: `'a` plus `F` are two impl generics. This test therefore exercises
// normal closure inference, not the blanket-impl hint path.
impl<'a, F> Marker for F
where
    F: Fn(&'a u32),
{}

fn register(_: impl Marker) {}

fn main() {
    register(|x| {
        let _: &u32 = x;
    });
}
