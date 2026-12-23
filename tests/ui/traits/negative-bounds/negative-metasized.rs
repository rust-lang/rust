//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ compile-flags: -Zinternal-testing-features
#![feature(negative_bounds)]
#![feature(sized_hierarchy)]

use std::marker::MetaSized;

fn foo<T: !MetaSized>() {}

fn bar<T: !Sized + MetaSized>() {
    foo::<T>();
    //~^ ERROR the trait bound `T: !MetaSized` is not satisfied
}

fn main() {
    foo::<()>();
    //~^ ERROR the trait bound `(): !MetaSized` is not satisfied
    foo::<str>();
    //~^ ERROR the trait bound `str: !MetaSized` is not satisfied
}
