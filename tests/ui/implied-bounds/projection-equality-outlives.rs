//@ revisions: current next
//@ [next] compile-flags: -Znext-solver
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ known-bug: unknown

// Reduced from fav_core. See also impl-trait/in-trait/opaque-implied-bounds-closures.rs.

trait Sets {
    type Set;
}

fn require_outlives<'a, T: 'a>() {}

fn without_equality<'a, S: Sets>(_: &'a S) {
    // `&'a S` implies `S: 'a`, which suffices to prove `S::Set: 'a`.
    require_outlives::<'a, S::Set>();
}

fn with_equality<'a, S: Sets<Set = T>, T>(_: &'a S) {
    // Normalizing `S::Set` to `T` loses the connection to `S`, so we can no longer use `S: 'a`.
    // These should compile.
    require_outlives::<'a, S::Set>();
    require_outlives::<'a, T>();
}

fn main() {}
