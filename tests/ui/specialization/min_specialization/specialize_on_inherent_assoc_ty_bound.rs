// Regression test for https://github.com/rust-lang/rust/issues/167482

//@ compile-flags: -Znext-solver

#![feature(inherent_associated_types)]
#![feature(min_specialization)]

struct S<T>(T);

impl<T: Clone> S<T> {
    type Assoc = u8;
}

trait X {
    fn f();
}

impl<T> X for T {
    default fn f() {}
}

impl<T: Clone> X for (T, S<T>::Assoc) {
    //~^ ERROR cannot specialize on trait `Clone`
    fn f() {}
}

fn main() {}
