//@ build-fail
//@ compile-flags: -Znext-solver

#![feature(gca_const_items, gca_min_const_items)]

use std::gca;

struct Dummy<const N: usize>;
trait HasCheck {
    const CHECK: usize;
}
impl<const N: usize> HasCheck for Dummy<N> {
    const CHECK: usize = {
        assert!(N > 0, "N must not be zero");
        //~^ ERROR evaluation panicked: N must not be zero
        0
    };
}

fn f<const N: usize>() -> usize
where
    [(); gca!(<Dummy<N> as HasCheck>::CHECK)]:,
{
    N
}

fn g<const N: usize>() -> usize {
    f::<N>()
}

fn main() {
    // This fails as expected
    // println!("{}", f::<0>());
    // This doesn't
    println!("{}", g::<0>());
}
