//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

#![feature(const_trait_impl)]

const trait Bar {}

trait Baz: const Bar {}

trait Foo {
    // Well-formedenss of `Baz` requires `<Self as Foo>::Bar: const Bar`.
    // Make sure we assemble a candidate for that via the item bounds.
    type Bar: Baz;
}

fn main() {}
