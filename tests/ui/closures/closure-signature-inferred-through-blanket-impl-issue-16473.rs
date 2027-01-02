//@ check-pass
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[old] known-bug: #124440
//
// The signature of the closure is inferred from the blanket impl of `Foo`
// (`impl<F: FnMut(&())> Foo for F`), so the bound `Bar<F>: Foo` is satisfied
// and no trait-bound error is emitted.
//
// Previously, the closure signature could not be deduced, which left the
// obligation ambiguous and caused the leak-check to report an error.
#![allow(warnings)]

trait Foo {}

impl<F> Foo for F where F: FnMut(&()) {}

struct Bar<F> {
    f: F,
}

impl<F> Foo for Bar<F> where F: Foo {}

fn assert_foo<F>(_: F)
where
    Bar<F>: Foo,
{
}

fn main() {
    assert_foo(|_| ());
}
