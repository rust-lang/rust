//@ revisions: diverges terminates
//@ compile-flags: -Znext-solver
//@[diverges] build-fail
//@[diverges] dont-check-compiler-stderr
//@[terminates] run-pass

#![feature(gca_min_const_items, gca_const_items)]
#![allow(incomplete_features, dead_code)]

use std::gca;

trait HasCheck {
    const CHECK: usize;
}

impl<T> HasCheck for T {
    const CHECK: usize = loop {
        //[diverges]~^ ERROR constant evaluation is taking a long time
        if std::mem::size_of::<T>() < 1 {
            break 1;
        }
    };
}

trait Diverge<const N: usize> {}
impl<T, const N: usize> Diverge<N> for T {}

trait Trait {}
impl<T: HasCheck + Diverge<{ gca!(T::CHECK) }>> Trait for T {}

fn foo<T: Trait>() {}

fn call_me<T>() {
    foo::<T>();
}

fn main() {
    #[cfg(diverges)]
    call_me::<u32>();
    #[cfg(terminates)]
    call_me::<()>();
}