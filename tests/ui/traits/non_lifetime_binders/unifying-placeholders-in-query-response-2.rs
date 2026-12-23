//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

#![feature(sized_hierarchy)]
#![feature(non_lifetime_binders)]

use std::marker::PointeeSized;

trait Id: PointeeSized {
    type Output: PointeeSized;
}

impl<T: PointeeSized> Id for T {
    type Output = T;
}

trait Everyone: PointeeSized {}
impl<T: PointeeSized> Everyone for T {}

fn hello() where for<T> <T as Id>::Output: Everyone {}

fn main() {
    hello();
}
