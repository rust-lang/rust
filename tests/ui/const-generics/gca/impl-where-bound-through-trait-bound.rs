//@ revisions: bad optimized good
//@[bad] build-fail
//@[optimized] build-fail
//@[optimized] compile-flags: -O
//@[good] run-pass
//@ compile-flags: -Znext-solver
//@ edition: 2024

#![feature(gca_const_items, gca_macroless_args, gca_min_const_items, generic_const_items)]
#![allow(incomplete_features, dead_code)]

const CHECK<const N: usize>: usize = {
    assert!(N > 0, "N must not be zero");
    //[bad,optimized]~^ ERROR evaluation panicked: N must not be zero
    0
};

trait Trait {}
struct S<const N: usize>;

impl<const N: usize> Trait for S<N> where [(); CHECK::<N>]: {}

impl<const N: usize> S<N>
where
    Self: Trait,
{
    fn f() -> usize {
        N
    }
}

fn g<const N: usize>() -> usize {
    S::<N>::f()
}

fn main() {
    #[cfg(any(bad, optimized))]
    assert_eq!(g::<0>(), 0);
    #[cfg(good)]
    assert_eq!(g::<1>(), 1);
}