//@ edition: 2024
//@ ignore-compare-mode-polonius (explicit revisions)
//@ revisions: nll polonius
//@ [nll] compile-flags: -Zpolonius=off
//@ [polonius] compile-flags: -Zpolonius=next

// Similar in theory to opaque-implied-outlives-region-constraints.rs. However,
// this test demonstrates that *type tests* generated from proving implied
// bounds of the parent (at each point where the opaque is live) are necessary
// to propagate loans correctly.

#![feature(return_type_notation)]
#![forbid(unsafe_code)]

use std::fmt::Display;

trait Make<'a>: Copy + Display {
    // The input implies `Self: 'a`, so the hidden type `Self` meets the `'a` bound.
    fn make(value: &'a Self) -> impl From<Self> + Display + 'a {
        *value
    }

    // Here `Self: 'x` follows from `Self: 'b` and `'b: 'x`, even though
    // the opaque doesn't capture `'b`.
    fn make_indirect<'x, 'b>(
        _: &'x &'b (),
        _: Option<&'b Self>,
        value: Self,
        _: &(),
    ) -> Box<impl Display + 'x + use<'a, 'x, Self>> {
        Box::new(value)
    }
}

impl<'a, T: Copy + Display> Make<'a> for T {}

trait Identity {
    type Id;
}

impl<T> Identity for T {
    type Id = T;
}

// Return type notation lets us use the opaque type without ever calling `make`.
// We must check its implied bound even when the type being tested is just `T`.
fn erase<'a, T: Make<'a>, E>(value: T) -> Box<dyn Display + 'a>
where
    T::make(..): Identity<Id = E>,
    //~^ ERROR the parameter type `T` may not live long enough
    E: From<T> + Display + 'a,
{
    Box::new(E::from(value))
}

fn hide<'a, T: Make<'a>>(value: T) -> Box<dyn Display + 'a> {
    // `Identity` makes rustc infer the return type of `T::make` for `E`.
    // Using that type here requires `T: 'a`, which we can't prove.
    erase(value)
    //~^ ERROR the parameter type `T` may not live long enough
}

// Explicit generic arguments take a different path through MIR type checking.
fn hide_explicit<'a, T: Make<'a>>(value: T) -> Box<dyn Display + 'a> {
    erase::<T, _>(value)
    //~^ ERROR the parameter type `T` may not live long enough
}

// We can expose the same missing bound without return type notation. The extra `&()`
// keeps the pointer higher-ranked, so the coercion loses `'b: 'x` (#25860).
// The indirect call must still enforce the opaque's implied bound.
fn hide_fn_ptr<'a, T: Make<'a>>(value: T) -> Box<dyn Display + 'a> {
    let make: fn(_, _, _, &()) -> _ = T::make_indirect;
    //~^ ERROR the parameter type `T` may not live long enough
    //~| ERROR the parameter type `T` may not live long enough
    make(&&(), None, value, &())
    //~^ ERROR the parameter type `T` may not live long enough
}

fn main() {
    let s = String::from("hello");
    let erased: Box<dyn Display + 'static> = hide(&s);
    let explicit: Box<dyn Display + 'static> = hide_explicit(&s);
    let indirect: Box<dyn Display + 'static> = hide_fn_ptr(&s);
    drop(s);
    println!("{erased} {explicit} {indirect}");
}
