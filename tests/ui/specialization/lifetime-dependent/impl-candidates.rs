//@ revisions: pass fail
//@[pass] check-pass
//@ aux-build: decide_bound.rs
//@ compile-flags: -Znext-solver=globally

// A MaySpec clause can be proven when the inner trait ref is known to be false.
// If we know that an impl could only have been written upstream or in the
// current crate and it doesn't exist, then we know it can't exist. However, if
// an impl can be written *downstream*, then we don't have enough information to
// prove the MaySpec clause.

extern crate decide_bound;
use decide_bound::{Buffer, Conditional, Pair, Wrapper, bounded};

// A downstream crate cannot implement the upstream trait for this upstream wrapper.
fn wrapper<T>(x: Wrapper<T>) { bounded(x); }

// The only Pair impl requires two different types.
fn tied<T>(x: Pair<T, T>) { bounded(x); }
#[cfg(fail)]
fn independent<T, U>(x: Pair<T, U>) {
    // FIXME: The only candidate is the impl for `Pair<u8, u16>`. Lifetimes cannot affect it.
    bounded(x);
    //[fail]~^ ERROR cannot decide the lifetime-dependent specialization bound
}

// FIXME: This should pass. The impl for `Buffer<7>` applies exactly when `N == 7`.
#[cfg(fail)]
fn buffer<const N: usize>(x: Buffer<N>) {
    bounded(x);
    //[fail]~^ ERROR cannot decide the lifetime-dependent specialization bound
}

// A downstream crate can implement Marker<Local> for u8, satisfying the impl's bound.
#[cfg(fail)]
fn conditional<T>(x: Conditional<T>) {
    bounded(x);
    //[fail]~^ ERROR type annotations needed
}
// Marker<Wrapper<T>> for u8 can only be implemented by an already-known crate.
fn closed_conditional<T>(x: Conditional<Wrapper<T>>) { bounded(x); }

trait Family { type Item; }
impl<T> Family for (T,) { type Item = T; }

struct RequiresU16<T>(T);
impl<T: Family<Item = u16>> decide_bound::Keep for RequiresU16<T> {}

fn matching_item<T: Family<Item = u16>>(x: RequiresU16<T>) { bounded(x); }

#[cfg(fail)]
fn incompatible_item<T: Family<Item = u8>>(x: RequiresU16<T>) {
    // FIXME: This should pass. The only impl requires the same associated type to be u16.
    bounded(x);
    //[fail]~^ ERROR type annotations needed
}

// Varying the lifetime cannot make a reference to u16 match the impl for &'static u8.
fn disjoint_reference<'a>(x: &'a u16) { bounded::<&'a u16>(x); }

fn main() {
    // The negative decision in incompatible_item succeeds for a concrete Item = u8.
    bounded(RequiresU16((0u8,)));
}
