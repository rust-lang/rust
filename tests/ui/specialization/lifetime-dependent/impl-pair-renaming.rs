//@ revisions: minimal combined fail
//@[combined] run-pass
//@ compile-flags: -Znext-solver=globally

// In order to add the MaySpec clausese to the parent impl, we map params based
// on the impl header. We must be sure to instantiate the child bounds with the
// parent args.

#![feature(min_specialization, where_clause_attrs)]
#![cfg_attr(not(minimal), feature(lifetime_dependent_specialization))]
#![allow(dead_code, incomplete_features)]

trait Convert<T> { fn convert(self) -> T; }
impl<'a: 'b, 'b> Convert<&'b u8> for &'a u8 {
    fn convert(self) -> &'b u8 { self }
}
impl Convert<()> for u8 { fn convert(self) {} }

struct Pair<A: Convert<B>, B>(A, B);
trait Pick<T>: Sized { fn pick(self) -> T; }

// Base.
impl<A: Convert<B>, B> Pick<A> for Pair<A, B> {
    default fn pick(self) -> A { self.0 }
}

// Specialized.
impl<A: Convert<B>, B: Convert<A>> Pick<B> for Pair<B, A> {
    //[minimal]~^ ERROR cannot specialize on trait `Convert`
    fn pick(self) -> B { self.1.convert() }
}

#[cfg(fail)]
fn missing<A: Convert<B>, B>(pair: Pair<A, B>) -> A {
    pair.pick()
    //[fail]~^ ERROR type annotations needed: cannot satisfy `#[rustc_may_spec] B: Convert<A>`
}

#[cfg(combined)]
fn pick<A: Convert<B>, B>(pair: Pair<A, B>) -> A
where
    #[rustc_may_spec] B: Convert<A>,
{
    pair.pick()
}

#[cfg(fail)]
fn escape<'a>(x: &'a u8) -> &'static u8 {
    let pair: Pair<&'static u8, &'a u8> = Pair(&1, x);
    pair.pick()
    //[fail]~^ ERROR lifetime may not live long enough
}

fn main() {
    #[cfg(combined)]
    {
        assert_eq!(pick(Pair(1u8, ())), 1);
        assert_eq!(*pick(Pair(&1u8, &2u8)), 2);
    }
}
