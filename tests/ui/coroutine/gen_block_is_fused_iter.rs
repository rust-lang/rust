//@ revisions: next old
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ edition: 2024
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![feature(gen_blocks)]

use std::iter::FusedIterator;

fn foo() -> impl FusedIterator {
    gen { yield 42 }
}

fn bar() -> impl FusedIterator<Item = u16> {
    gen { yield 42 }
}

fn baz() -> impl FusedIterator + Iterator<Item = i64> {
    gen { yield 42 }
}

fn main() {}
