//@ revisions: pass fail
//@[pass] check-pass
//@ aux-build: decide_bound.rs
//@ compile-flags: -Znext-solver=globally

// MaySpec obligations can use ordinary positive proofs or matching caller decisions.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

extern crate decide_bound;
use decide_bound::{Keep, With, bounded, with};

fn forward<T>(x: T)
where
    #[rustc_may_spec] T: Keep,
    T: Clone,
{
    bounded(x.clone());
}

// Infer the callee's omitted region from the marker, or use an explicitly equal region.
fn inferred_lifetime<'a, T, U>() where #[rustc_may_spec] T: With<'a, U> {
    with::<T, U>();
}

fn equal_lifetimes<'a: 'b, 'b: 'a, T, U>() where #[rustc_may_spec] T: With<'a, U> {
    with::<'b, T, U>();
}

#[cfg(fail)]
fn one_way<'a: 'b, 'b, T, U>() where #[rustc_may_spec] T: With<'a, U> {
    // Shortening a trait argument can change which impl applies. Equality is required.
    with::<'b, T, U>();
    //[fail]~^ ERROR lifetime may not live long enough
}

// Caller markers are alternatives: finding the exact 'b marker must suffice.
fn multiple_bounds<'a, 'b, T, U>() where
    #[rustc_may_spec] T: With<'a, U>,
    #[rustc_may_spec] T: With<'b, U>,
{
    with::<'b, T, U>();
}

#[cfg(fail)]
fn missing<T>(x: T) {
    // Nothing says whether an arbitrary T has a lifetime-sensitive Keep impl.
    bounded(x);
    //[fail]~^ ERROR type annotations needed
}

#[cfg(fail)]
fn undecided<'a>(x: &'a u8) {
    // The upstream impl applies at 'static, so the negative decision is unavailable.
    bounded::<&'a u8>(x);
    //[fail]~^ ERROR lifetime may not live long enough
}

fn main() {
    forward(1u8);
}

fn outlives_static<'a: 'static>(x: &'a u8) {
    bounded::<&'a u8>(x);
}

fn static_fn_ptr() -> fn(&'static u8) {
    bounded::<&'static u8>
}

#[cfg(fail)]
fn short_fn_ptr<'a>() -> fn(&'a u8) {
    bounded::<&'a u8>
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
    // The u8 argument does not decide With<'static, ()>; its impl needs 'a: 'static.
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

mod projection_equality {
    use std::iter::Once;

    trait Shared {}
    impl<'a, I: Iterator<Item = (&'a str, &'a str)>> Shared for I {}
    trait Independent {}
    impl<'a, 'b, I: Iterator<Item = (&'a str, &'b str)>> Independent for I {}

    fn shared<I>() where #[rustc_may_spec] I: Shared {}
    fn independent<I>() where #[rustc_may_spec] I: Independent {}

    fn equal<'a>() { shared::<Once<(&'a str, &'a str)>>(); }
    fn one_way<'a: 'b, 'b>() {
        independent::<Once<(&'a str, &'b str)>>();
        #[cfg(fail)]
        shared::<Once<(&'a str, &'b str)>>();
        //[fail]~^ ERROR lifetime may not live long enough
    }
}
