//@ check-pass
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

#![feature(coroutines, coroutine_trait)]

use std::ops::Coroutine;

pub fn example() -> impl for<'a> Coroutine<'a> {
    #[coroutine]
    || yield &1
}

fn main() {}
