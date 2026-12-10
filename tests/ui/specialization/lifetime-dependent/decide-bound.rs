//@ revisions: pass fail
//@[pass] check-pass
//@ aux-build: decide_bound.rs
//@ compile-flags: -Znext-solver=globally
#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

extern crate decide_bound;
use decide_bound::{Keep, With, bounded, with};

macro_rules! declare_forward {
    () => {
        fn forward<T>(x: T)
        where
            #[rustc_may_spec] T: Keep,
            T: Clone,
        {
            bounded(x.clone());
        }
    };
}
declare_forward!();

fn inferred_lifetime<'a, T, U>() where #[rustc_may_spec] T: With<'a, U> {
    with::<T, U>();
}

fn equal_lifetimes<'a: 'b, 'b: 'a, T, U>() where #[rustc_may_spec] T: With<'a, U> {
    with::<'b, T, U>();
}

#[cfg(fail)]
fn one_way<'a: 'b, 'b, T, U>() where #[rustc_may_spec] T: With<'a, U> {
    with::<'b, T, U>();
    //[fail]~^ ERROR lifetime may not live long enough
}

fn multiple_bounds<'a, 'b, T, U>() where
    #[rustc_may_spec] T: With<'a, U>,
    #[rustc_may_spec] T: With<'b, U>,
{
    with::<'b, T, U>();
}

#[cfg(fail)]
fn missing<T>(x: T) {
    bounded(x);
    //[fail]~^ ERROR type annotations needed
}

#[cfg(fail)]
fn undecided<'a>(x: &'a u8) {
    bounded::<&'a u8>(x);
    //[fail]~^ ERROR lifetime may not live long enough
}

#[cfg(fail)]
fn unrelated_to_both<'a, 'b, 'c, T, U>()
where
    #[rustc_may_spec] T: With<'a, U>,
    #[rustc_may_spec] T: With<'b, U>,
    'c: 'c,
{
    with::<'c, T, U>();
    //[fail]~^ ERROR type annotations needed
}

fn main() {
    forward(1u8);
}

fn outlives_static<'a: 'static>(x: &'a u8) {
    bounded::<&'a u8>(x);
}

// FIXME: The impl for &'static u8 decides this call for every 'a. Forwarding
// the caller's marker instead introduces the unnecessary bound 'a: 'static.
#[cfg(fail)]
fn static_call_with_caller_bound<'a>() where #[rustc_may_spec] &'a u8: Keep {
    bounded::<&'static u8>(&1);
    //[fail]~^ ERROR lifetime may not live long enough
}

fn ordinary_impl_after_ambiguous_forwarding<'a, 'b, 'c: 'static>(x: &'c u8)
where
    #[rustc_may_spec] &'a u8: Keep,
    #[rustc_may_spec] &'b u8: Keep,
{
    // Forwarding would need 'c = 'a or 'c = 'b. The impl only needs 'c: 'static.
    bounded::<&'c u8>(x);
}

struct Borrow<'a>(&'a ());
impl<'a: 'b, 'b> With<'b, ()> for Borrow<'a> {}

#[cfg(fail)]
fn wrong_trait_argument<'a>() where #[rustc_may_spec] Borrow<'a>: With<'static, u8> {
    with::<'static, Borrow<'a>, ()>();
    //[fail]~^ ERROR lifetime may not live long enough
}

fn weaker_impl_constraints<'a: 'b, 'b>()
where
    #[cfg(fail)]
    #[rustc_may_spec]
    Borrow<'a>: With<'a, ()>,
{
    // FIXME: Both revisions should pass with 'a: 'b from the impl. Forwarding the extra
    // caller marker in the fail revision unnecessarily requires 'b: 'a as well.
    with::<'b, Borrow<'a>, ()>();
    //[fail]~^ ERROR lifetime may not live long enough
}
