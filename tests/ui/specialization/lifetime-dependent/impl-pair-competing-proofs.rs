//@ revisions: pass fail
//@[pass] run-pass
//@ compile-flags: -Znext-solver=globally

// Constraints from a MaySpec clause in the environment and from ordinary proofs
// can require different region constraints, and there is not necessary a "best"
// answer. A lack of OR region constraints means that we currently must use
// imperfect heuristics.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

trait Keep<'b> {}
impl<'a: 'b, 'b> Keep<'b> for &'a u8 {}
trait Read<'b>: Sized { type Item; fn read(self, token: &'b ()) -> u8; }
impl<'b, T> Read<'b> for T {
    type Item = u8;
    default fn read(self, _: &'b ()) -> u8 { 1 }
}
impl<'b, T: Keep<'b>> Read<'b> for T {
    fn read(self, _: &'b ()) -> u8 { 2 }
}

// The parent forwards the caller's decision if 'a = 'c; the child needs 'a: 'b.
// Only borrow checking distinguishes which constraints hold.
fn forwarded<'a: 'c, 'b, 'c: 'a>(x: &'a u8, token: &'b ()) -> u8
where #[rustc_may_spec] &'c u8: Keep<'b>,
{
    <&'a u8 as Read<'b>>::read(x, token)
}

#[cfg(fail)]
fn projection<'a: 'c, 'b, 'c: 'a>()
where #[rustc_may_spec] &'c u8: Keep<'b>,
{
    // FIXME: Item is inherited unchanged, but normalization still requires 'a: 'b.
    let _: <&'a u8 as Read<'b>>::Item = 0u8;
    //[fail]~^ ERROR lifetime may not live long enough
}

#[cfg(fail)]
fn independent<'a: 'b, 'b, 'c: 'b>(x: &'a u8, token: &'b ()) -> u8
//[fail]~^ ERROR one or more lifetime errors were found in this item
where #[rustc_may_spec] &'c u8: Keep<'b>,
{
    // FIXME: Only the child proof works. Preferring the parent equates unrelated borrows.
    <&'a u8 as Read<'b>>::read(x, token)
    //[fail]~^ ERROR lifetime may not live long enough
    //[fail]~| ERROR lifetime may not live long enough
}

fn main() {
    let x = 42;
    assert_eq!(forwarded(&x, &()), 2);
}
