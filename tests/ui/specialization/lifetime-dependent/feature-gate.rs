// gate-test-lifetime_dependent_specialization
#![feature(rustc_attrs, where_clause_attrs)]
#![allow(internal_features)]

fn gated<T>()
where
    #[rustc_may_spec] T: Copy,
    //~^ ERROR the `rustc_may_spec` attribute is an experimental feature
{}

fn main() {}
