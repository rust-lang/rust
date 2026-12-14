//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

trait Keep<'a> {}
trait Guard<A: ?Sized> {}

fn invalid<'a, 'b, T>()
where
    #[rustc_may_spec] T: Copy + Clone,
    //~^ ERROR `#[rustc_may_spec]` requires one unmodified trait bound
    #[rustc_may_spec] T: ?Sized,
    //~^ ERROR `#[rustc_may_spec]` requires one unmodified trait bound
    #[rustc_may_spec] 'a: 'b,
    //~^ ERROR `#[rustc_may_spec]` requires one unmodified trait bound
    #[rustc_may_spec] T: 'a,
    //~^ ERROR `#[rustc_may_spec]` requires one unmodified trait bound
    #[rustc_may_spec] for<'c> T: Keep<'c>,
    //~^ ERROR binders are not allowed in a `#[rustc_may_spec] clause
    #[rustc_may_spec] T: for<'c> Keep<'c>,
    //~^ ERROR binders are not allowed in a `#[rustc_may_spec] clause
    #[rustc_may_spec] T: Iterator<Item = u8>,
    //~^ ERROR associated item constraints are not allowed in a `#[rustc_may_spec] clause
    #[rustc_may_spec] T: Guard<for<'c> fn(&'c u8)>,
    //~^ ERROR binders are not allowed in a `#[rustc_may_spec] clause
    #[rustc_may_spec] T: Guard<dyn Iterator<Item = u8>>,
    //~^ ERROR associated item constraints are not allowed in a `#[rustc_may_spec] clause
    #[rustc_may_spec] T: Iterator<Item: Copy>,
    //~^ ERROR associated item constraints are not allowed in a `#[rustc_may_spec] clause
{}

struct Wrapper<T>(T)
where
    #[rustc_may_spec] T: Copy;
//~^ ERROR `#[rustc_may_spec]` is only supported on free functions

impl Wrapper<u8> {
    fn method<T>() where #[rustc_may_spec] T: Copy {}
    //~^ ERROR `#[rustc_may_spec]` is only supported on free functions
}

unsafe extern "C" {
    fn foreign() where #[rustc_may_spec] u8: Copy;
    //~^ ERROR `#[rustc_may_spec]` is only supported on free functions
}

fn main() {}
