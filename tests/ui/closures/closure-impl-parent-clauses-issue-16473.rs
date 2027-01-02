//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Marker
where
    Self: Send,
{}

// The trait-level `where Self: Send` clause is compatible with the
// blanket impl and does not affect closure signature inference.
impl<F: Fn(u32) -> u32 + Send> Marker for F {}

fn register(_: impl Marker) {}

fn main() {
    register(|x| x.reverse_bits());
}
