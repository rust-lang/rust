// FIXME: This should compile.
// See https://github.com/rust-lang/project-const-generics/issues/105

//@ compile-flags: -Znext-solver=globally

#![feature(gca_const_items)]
#![feature(gca_min_const_items)]

trait Trait {
    const A: usize;
}

fn f<T: Trait<A = 3>>(n: usize) -> bool {
    match n {
        T::A => true,
        //~^ ERROR constant pattern cannot depend on generic parameters
        _ => false,
    }
}

fn main() {}
