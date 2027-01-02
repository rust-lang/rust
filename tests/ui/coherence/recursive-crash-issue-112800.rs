//! Regression test for <https://github.com/rust-lang/rust/issues/112800>

#![recursion_limit = "1024"]

struct Cons<A, B>(A, B);

trait Concat {}

impl<A, B> Concat for (A, B) {}

trait Flat {
    type Output;
}

impl<A, B: Flat> Flat for Cons<A, B> {
    type Output = Cons<A, B::Output>;
}

impl<A, B, C: Flat> Flat for Cons<Cons<A, B>, C>
//~^ ERROR: conflicting implementations of trait `Flat` for type `Cons<Cons<_, _>, _>` [E0119]
where
    Cons<A, B>: Flat,
    (<Cons<A, B> as Flat>::Output, C::Output): Concat,
{
    type Output = ();
}

fn main() {}
