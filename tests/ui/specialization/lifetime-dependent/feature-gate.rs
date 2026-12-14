//@ revisions: missing_lifetime missing_where next old incompatible
//@[next] check-pass
//@ compile-flags: -Znext-solver=globally
//@[old] compile-flags: -Znext-solver=no
//@ ignore-compare-mode-next-solver (explicit revisions)
// gate-test-lifetime_dependent_specialization

#![feature(rustc_attrs)]
#![cfg_attr(not(missing_lifetime), feature(lifetime_dependent_specialization))]
//[old]~^ ERROR `lifetime_dependent_specialization` requires -Znext-solver=globally
//[incompatible]~^^ ERROR `specialization` and `lifetime_dependent_specialization` are incompatible
#![cfg_attr(not(missing_where), feature(where_clause_attrs))]
#![cfg_attr(incompatible, feature(specialization))]
#![allow(incomplete_features, internal_features)]

#[cfg(any(missing_lifetime, missing_where))]
fn guarded<T>()
where
    #[rustc_may_spec] T: Copy,
    //[missing_lifetime]~^ ERROR the `rustc_may_spec` attribute is an experimental feature
    //[missing_where]~^^ ERROR attributes in `where` clause are unstable
{}

fn main() {}
