//@ compile-flags: -Znext-solver=globally
#![feature(lifetime_dependent_specialization)]
#![allow(incomplete_features)]

fn guarded<T>()
where
    #[rustc_may_spec] T: Copy,
    //~^ ERROR attributes in `where` clause are unstable
{}

fn main() {}
