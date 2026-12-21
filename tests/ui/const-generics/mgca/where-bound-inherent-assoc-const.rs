// Regression test for https://github.com/rust-lang/rust/issues/167944

//@ check-pass
//@ compile-flags: -Znext-solver

#![feature(gca_min_const_items)]
#![feature(gca_const_items)]
#![feature(inherent_associated_types)]

struct S;
impl S {
    const C: usize = 1;
}

fn f()
where
    [(); std::gca!(S::C)]:,
{
}

fn main() {}
