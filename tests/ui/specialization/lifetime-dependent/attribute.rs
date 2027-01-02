//@ compile-flags: -Znext-solver=globally

// The decision marker belongs on a where predicate, takes no arguments, and
// cannot be repeated. Validate these rules after macro expansion as well.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

#[rustc_may_spec]
//~^ ERROR the `rustc_may_spec` attribute cannot be used on functions
fn wrong_target() {}

fn malformed<T>()
where
    #[rustc_may_spec(arg)] T: Copy,
    //~^ ERROR malformed `rustc_may_spec` attribute input
{}

macro_rules! duplicate {
    () => {
        fn duplicate<T>()
        where
            #[rustc_may_spec]
            #[rustc_may_spec] T: Copy,
            //~^ ERROR duplicate `rustc_may_spec` attributes
        {}
    };
}
duplicate!();

fn main() {}
